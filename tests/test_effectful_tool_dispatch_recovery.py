"""Private actual local effects and exact write-ahead receipt recovery."""
from __future__ import annotations

import json
import os

import pytest

from swaag.history import HistoryStore
from swaag.runtime import AgentRuntime
from swaag.tools.base import Tool
from swaag.tools.builtin import CalculatorTool
from swaag.tools.registry import ToolRegistry
from swaag.types import ToolExecutionResult
from swaag.workers import WorkerManager
from tests.test_agent_action_loop import FakeModelClient
from tests.test_effectful_tool_deadline import config_for, DeadlineFixture


class InterruptedReceipt(BaseException):
    """Fault injection at a specific commit boundary, not a process-kill claim."""


class AppendFixture(Tool):
    name = "append_fixture"
    description = "Append one deterministic line to the owned fixture only."
    input_schema = {"type":"object","properties":{},"required":[],
                    "additionalProperties":False}

    def __init__(self, path, *, kind="stateful", timeout=5.0):
        self.path = path
        self.kind = kind
        self.timeout = timeout
        self.calls = 0
        self.on_execute = None

    def validate(self, raw_input):
        return {}

    def execution_timeout_seconds(self, context):
        return self.timeout

    def execute(self, validated_input, context):
        self.calls += 1
        if self.on_execute is not None:
            self.on_execute(context)
        with self.path.open("ab") as f:
            f.write(b"one actual private fixture effect\n")
            f.flush()
            os.fsync(f.fileno())
        return ToolExecutionResult(self.name, {"ok":True}, "fixture appended")

    def verify_effect(self, result, environment):
        return self.path.is_file(), {"fixture_exists": self.path.is_file()}


def runtime_for(make_config, tool, cfg=None):
    client = FakeModelClient([])
    cfg = cfg or config_for(make_config, tool)
    return AgentRuntime(cfg, model_client=client,
                        tool_registry=ToolRegistry([tool,CalculatorTool()])), client


def journal(runtime, sid):
    return runtime.history.history_path(sid)


def interrupt_result(runtime, sid, tool, monkeypatch):
    original = runtime.history.record_event
    def fail_before_result(state, event_type, payload, **kwargs):
        if event_type == "tool_result" and payload.get("tool_name") == tool.name:
            raise InterruptedReceipt("exact terminal append interrupted")
        return original(state, event_type, payload, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(runtime.history, "record_event", fail_before_result)
        with pytest.raises(InterruptedReceipt, match="terminal append"):
            runtime.execute_tool_once(tool.name, {}, session_id=sid)


@pytest.mark.parametrize("kind", ["stateful", "side_effect"])
def test_missing_terminal_receipt_refuses_actual_effect_reentry(make_config,tmp_path,monkeypatch,kind):
    path = tmp_path/"effect.txt"
    tool = AppendFixture(path, kind=kind)
    runtime,client = runtime_for(make_config, tool)
    sid = runtime.create_or_load_session().session_id
    interrupt_result(runtime,sid,tool,monkeypatch)
    assert path.read_bytes() == b"one actual private fixture effect\n"
    assert tool.calls == 1
    before = journal(runtime,sid).read_bytes()
    events = runtime.history.read_history(sid)
    assert len([e for e in events if e.type=="tool_called"]) == 1
    assert not any(e.type in ("tool_result","tool_error") for e in events)
    fresh,fresh_client = runtime_for(make_config, tool, cfg=runtime.config)
    # The original implementation actually executes the second append
    # here. Candidate must refuse before any mutation or model dispatch.
    with pytest.raises(ValueError,match="uncertain original tool effect"):
        fresh.execute_tool_once(tool.name,{},session_id=sid)
    assert path.read_bytes() == b"one actual private fixture effect\n"
    assert tool.calls==1 and not fresh_client.requests and not client.requests
    assert journal(fresh,sid).read_bytes()==before
    assert fresh.history.has_unresolved_tool_effect(sid)
    with pytest.raises(ValueError,match="uncertain original tool effect"):
        fresh.run_turn("Continue",session_id=sid)
    assert journal(fresh,sid).read_bytes()==before


@pytest.mark.parametrize("kind",["stateful","side_effect"])
def test_exact_intent_committed_before_actual_callable_and_result_resolves(make_config,tmp_path,kind):
    tool=AppendFixture(tmp_path/"effect.txt",kind=kind)
    runtime,_=runtime_for(make_config,tool)
    sid=runtime.create_or_load_session().session_id
    observed=[]
    def on_execute(context):
        rows=[json.loads(line) for line in journal(runtime,sid).read_text().splitlines()]
        intent=rows[-1]
        assert intent["type"]=="tool_dispatch_intent"
        assert intent["payload"]=={"call_id":context.tool_call_id,"tool_name":tool.name,"tool_kind":kind}
        original=[e for e in rows if e["type"]=="tool_called" and e["payload"]["call_id"]==context.tool_call_id]
        assert len(original)==1 and original[0]["sequence"]<intent["sequence"]
        observed.append(intent["hash"])
    tool.on_execute=on_execute
    for _ in range(2):
        result=runtime.execute_tool_once(tool.name,{},session_id=sid)
        assert result.tool_result is not None and result.error is None
        assert not runtime.history.has_unresolved_tool_effect(sid)
    assert tool.calls==len(observed)==2 and len(set(observed))==2
    assert tool.path.read_bytes()==b"one actual private fixture effect\n"*2
    fresh=HistoryStore(runtime.config.sessions.root)
    assert not fresh.has_unresolved_tool_effect(sid)


@pytest.mark.parametrize("committed",[False,True])
def test_intent_append_interruption_never_submits_callable(make_config,tmp_path,monkeypatch,committed):
    tool=AppendFixture(tmp_path/"effect.txt")
    runtime,_=runtime_for(make_config,tool)
    sid=runtime.create_or_load_session().session_id
    original=runtime.history.record_event
    def interrupt(state,event_type,payload,**kwargs):
        if event_type=="tool_dispatch_intent":
            if committed:
                original(state,event_type,payload,**kwargs)
            raise InterruptedReceipt("intent append interrupted")
        return original(state,event_type,payload,**kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(runtime.history,"record_event",interrupt)
        with pytest.raises(InterruptedReceipt,match="intent append"):
            runtime.execute_tool_once(tool.name,{},session_id=sid)
    assert tool.calls==0 and not tool.path.exists()
    before=journal(runtime,sid).read_bytes()
    fresh,_=runtime_for(make_config,tool,cfg=runtime.config)
    assert fresh.history.has_unresolved_tool_effect(sid) is committed
    if committed:
        with pytest.raises(ValueError,match="uncertain original tool effect"):
            fresh.execute_tool_once(tool.name,{},session_id=sid)
        assert tool.calls==0 and not tool.path.exists()
        assert journal(fresh,sid).read_bytes()==before
    else:
        assert fresh.execute_tool_once(tool.name,{},session_id=sid).tool_result is not None
        assert tool.calls==1 and tool.path.is_file()


def test_completed_ordinary_error_is_observed_not_an_unpaired_dispatch(make_config):
    tool=DeadlineFixture(kind="stateful",internal_timeout=True)
    runtime,_=runtime_for(make_config,tool)
    result=runtime.execute_tool_once(tool.name,{})
    assert result.error["error_type"]=="TimeoutError" and tool.finished.is_set()
    events=runtime.history.read_history(result.session_id)
    intent=next(e for e in events if e.type=="tool_dispatch_intent")
    error=next(e for e in events if e.type=="tool_error")
    assert intent.payload["call_id"]==error.payload["call_id"]
    assert not runtime.history.has_unresolved_tool_effect(result.session_id)


@pytest.mark.parametrize("mode",["invalid","pure","caller_managed","denied"])
def test_no_threaded_effect_intent_outside_admitted_boundary(make_config,tmp_path,mode):
    if mode=="pure":
        tool=DeadlineFixture(kind="pure")
    else:
        tool=AppendFixture(tmp_path/"effect.txt",timeout=0 if mode=="invalid" else None if mode=="caller_managed" else 5.0)
    cfg=config_for(make_config,tool)
    if mode=="denied":cfg.tools.allow_stateful_tools=False
    runtime,_=runtime_for(make_config,tool,cfg=cfg)
    result=runtime.execute_tool_once(tool.name,{})
    events=runtime.history.read_history(result.session_id)
    intents = [e for e in events if e.type=="tool_dispatch_intent"]
    assert len(intents) == (1 if mode == "caller_managed" else 0)
    assert not runtime.history.has_unresolved_tool_effect(result.session_id)
    if mode in ("invalid","denied"):
        assert result.error is not None and tool.calls==0
    else:
        assert result.tool_result is not None and tool.calls==1


def synthetic(history,state,case):
    common={"call_id":"tool_call_fixture","tool_name":"fixture"}
    intent={**common,"tool_kind":"stateful"}
    def called():history.record_event(state,"tool_called",{**common,"tool_input":{}})
    def marker():history.record_event(state,"tool_dispatch_intent",intent)
    def receipt(kind="tool_result",**overrides):
        payload={**common,**overrides}
        if kind=="tool_result":
            payload.update(raw_input={},validated_input={},output={"ok":True})
        else:payload.update(tool_input={},error="fixture failure",error_type="TimeoutError")
        history.record_event(state,kind,payload)
    if case!="no_called":called()
    if case=="legacy":return
    if case=="prior_result":receipt()
    marker()
    if case=="duplicate_marker":marker()
    if case=="duplicate_called":called()
    if case in {"success","duplicate_receipt","duplicate_marker","duplicate_called","no_called","prior_result"}:receipt()
    elif case=="error":receipt("tool_error")
    elif case=="wrong_name":receipt(tool_name="different")
    elif case=="wrong_id":receipt(call_id="other_call")
    elif case=="uncertain_then_result":
        receipt("tool_error",tool_effect_outcome_uncertain=True);receipt()
    if case=="duplicate_receipt":receipt()


@pytest.mark.parametrize("case,blocked",[
    ("legacy",False),("success",False),("error",False),("missing",True),
    ("wrong_name",True),("wrong_id",True),("prior_result",True),
    ("duplicate_marker",True),("duplicate_called",True),("duplicate_receipt",True),
    ("no_called",True),("uncertain_then_result",True)])
def test_exact_canonical_receipt_identity_and_order(make_config,case,blocked):
    cfg=make_config(); history=HistoryStore(cfg.sessions.root)
    state=history.create(config_fingerprint="fixture",model_base_url="http://fixture")
    synthetic(history,state,case)
    before=history.history_path(state.session_id).read_bytes()
    fresh=HistoryStore(cfg.sessions.root)
    assert fresh.has_unresolved_tool_effect(state.session_id) is blocked
    assert history.history_path(state.session_id).read_bytes()==before


def test_missing_derived_intent_cannot_clear_original_fence(make_config):
    cfg=make_config();history=HistoryStore(cfg.sessions.root)
    state=history.create(config_fingerprint="fixture",model_base_url="http://fixture")
    synthetic(history,state,"missing")
    before=history.history_path(state.session_id).read_bytes()
    with history._sqlite_connect() as db:
        db.execute("DELETE FROM events WHERE session_id=? AND event_type='tool_dispatch_intent'",(state.session_id,))
        db.commit()
    assert HistoryStore(cfg.sessions.root).has_unresolved_tool_effect(state.session_id)
    assert history.history_path(state.session_id).read_bytes()==before


def test_worker_reentry_refuses_missing_effect_receipt_and_keeps_pending_control(make_config,tmp_path,monkeypatch):
    tool=AppendFixture(tmp_path/"effect.txt")
    runtime,client=runtime_for(make_config,tool)
    manager=WorkerManager(runtime,max_workers=1)
    worker=manager.create("Private fixture task.")
    try:
        interrupt_result(runtime,worker.session_id,tool,monkeypatch)
        manager.store.transition(worker.worker_id,"failed",expected={"created"},event_type="worker_failed")
        runtime.history.enqueue_control_message(worker.session_id,"Pending direction.",
            control_id="fixture_pending",source="worker_control")
    finally:manager.shutdown(wait=True)
    fresh,fresh_client=runtime_for(make_config,tool,cfg=runtime.config)
    reopened=WorkerManager(fresh,max_workers=1)
    try:
        before=journal(fresh,worker.session_id).read_bytes()
        for attempt in (lambda:reopened.resume(worker.worker_id),
                        lambda:reopened.message(worker.worker_id,"New direction",resume_if_idle=False),
                        lambda:reopened.dispatch_pending_controls_for_session(worker.session_id)):
            with pytest.raises(ValueError,match="uncertain original tool effect"):attempt()
        reopened.store.transition(worker.worker_id,"queued",expected={"failed"},event_type="worker_resumed")
        reopened._submit(worker.worker_id)
        final=reopened.wait(worker.worker_id,timeout_seconds=10)
        assert final.status=="failed" and final.run_count==0
        assert any(e.event_type=="worker_original_tool_replay_blocked" for e in reopened.events(worker.worker_id))
        assert [x["control_id"] for x in fresh.history.list_pending_control_messages(worker.session_id)]==["fixture_pending"]
        assert journal(fresh,worker.session_id).read_bytes()==before
        assert tool.calls==1 and not client.requests and not fresh_client.requests
        assert tool.path.read_bytes()==b"one actual private fixture effect\n"
    finally:reopened.shutdown(wait=True)


def test_orchestrator_does_not_dispatch_fast_reply_after_unpaired_effect(make_config):
    from tests.test_fast_foreground_reply import setup,fast
    service,runtime,client=setup(make_config,[fast("answer","must not dispatch")])
    try:
        receipt=service._receive_orchestrator_message("Pending direction",control_id="fixture_pending")
        state=runtime.history.rebuild_from_history(receipt["session_id"],write_projections=False)
        synthetic(runtime.history,state,"missing")
        before=journal(runtime,state.session_id).read_bytes()
        with pytest.raises(ValueError,match="uncertain original tool effect"):
            service._orchestrator_message_locked(receipt)
        assert not client.requests and journal(runtime,state.session_id).read_bytes()==before
        assert [x["control_id"] for x in runtime.history.list_pending_control_messages(state.session_id)]==["fixture_pending"]
    finally:service.close()


@pytest.mark.parametrize("kind", ["stateful", "side_effect"])
def test_caller_managed_tool_interruption_fences_real_effect(make_config, tmp_path, monkeypatch, kind):
    """An unbounded/caller-managed tool must journal intent before its effect."""
    path = tmp_path / "caller-managed-effect.txt"
    tool = AppendFixture(path, kind=kind, timeout=None)
    runtime, _ = runtime_for(make_config, tool)
    sid = runtime.create_or_load_session().session_id
    interrupt_result(runtime, sid, tool, monkeypatch)
    assert path.read_bytes() == b"one actual private fixture effect\n"
    events = runtime.history.read_history(sid)
    assert [e.type for e in events if e.type == "tool_dispatch_intent"] == ["tool_dispatch_intent"]
    assert runtime.history.has_unresolved_tool_effect(sid)
    before = journal(runtime, sid).read_bytes()
    fresh, _ = runtime_for(make_config, tool, cfg=runtime.config)
    with pytest.raises(ValueError, match="uncertain original tool effect"):
        fresh.execute_tool_once(tool.name, {}, session_id=sid)
    assert tool.calls == 1
    assert path.read_bytes() == b"one actual private fixture effect\n"
    assert journal(fresh, sid).read_bytes() == before


def test_legacy_artifact_after_unfinished_call_fences_replay(make_config):
    """Historical caller-managed tool output without a receipt is uncertain."""
    from swaag.types import SessionState
    runtime, _ = runtime_for(make_config, AppendFixture(None))
    sid = runtime.create_or_load_session().session_id
    state = runtime.create_or_load_session(sid)
    runtime.history.record_event(state, "tool_called", {
        "call_id": "legacy-artifact-call", "tool_name": "agent_workspace", "tool_input": {}
    })
    assert not runtime.history.has_unresolved_tool_effect(sid)
    runtime.history.record_event(state, "artifact_created", {
        "artifact_id": "legacy-output", "kind": "agent_workspace_stdout",
        "path": "/private/legacy-output", "size_chars": 0, "sha256": "0" * 64,
    })
    assert runtime.history.has_unresolved_tool_effect(sid)
    with pytest.raises(ValueError, match="uncertain original tool effect"):
        runtime.execute_tool_once("append_fixture", {}, session_id=sid)


def test_legacy_artifact_after_resolved_call_does_not_fence(make_config):
    runtime, _ = runtime_for(make_config, AppendFixture(None))
    sid = runtime.create_or_load_session().session_id
    state = runtime.create_or_load_session(sid)
    runtime.history.record_event(state, "tool_called", {
        "call_id": "legacy-completed", "tool_name": "agent_workspace", "tool_input": {}
    })
    runtime.history.record_event(state, "tool_result", {
        "call_id": "legacy-completed", "tool_name": "agent_workspace",
        "raw_input": {}, "validated_input": {}, "output": "ok"
    })
    runtime.history.record_event(state, "artifact_created", {
        "artifact_id": "legacy-output", "kind": "agent_workspace_stdout",
        "path": "/private/legacy-output", "size_chars": 0, "sha256": "0" * 64,
    })
    assert not runtime.history.has_unresolved_tool_effect(sid)
