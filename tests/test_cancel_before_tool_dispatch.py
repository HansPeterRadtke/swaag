"""Actual local fixture effects, deterministic model wire, no provider access."""
import threading

import pytest

from swaag.runtime import AgentRuntime
from swaag.tools.builtin import WriteFileTool
from swaag.tools.registry import ToolRegistry
from swaag.workers import WorkerManager
from tests.test_agent_action_loop import FakeModelClient, _action
from tests.test_runtime_external_tool_recovery import Adapter, NAME, LINE, runtime_for


@pytest.mark.parametrize("kind", ["local", "external"])
@pytest.mark.parametrize("cancel", [True, False])
def test_cancel_during_tool_preparation_never_dispatches(make_config, tmp_path, monkeypatch, kind, cancel):
    path = tmp_path / "effect.txt"
    path.write_bytes(b"before\n")
    prepared, release = threading.Event(), threading.Event()
    if kind == "local":
        model = FakeModelClient([
            _action(tool_calls=[("write_file", {"path": str(path), "content": "after\n", "create": False})],
                    continue_loop=True),
            _action(message="Done."),
        ])
        cfg = make_config(model__context_limit=32000,
            tools__enabled=["write_file"], tools__allow_stateful_tools=True,
            tools__allow_side_effect_tools=True, runtime__completion_evaluation_enabled=False)
        runtime = AgentRuntime(cfg, model_client=model, tool_registry=ToolRegistry([WriteFileTool()]))
        tool_name = "write_file"
        expected = b"after\n"
    else:
        adapter = Adapter(path, "success")
        runtime, model = runtime_for(make_config, adapter, responses=[
            _action(tool_calls=[(NAME, {"key": "alpha"})], continue_loop=True),
            _action(message="Done."),
        ])
        tool_name = NAME
        expected = b"before\n" + LINE

    record = runtime.history.record_event
    def gate(state, event_type, payload, **kwargs):
        result = record(state, event_type, payload, **kwargs)
        if event_type == "tool_execution_context" and payload.get("tool_name") == tool_name:
            prepared.set()
            assert release.wait(15), "fixture gate did not release"
        return result

    monkeypatch.setattr(runtime.history, "record_event", gate)
    manager = WorkerManager(runtime, max_workers=1)
    worker = manager.create("Perform the explicit private fixture operation.")
    try:
        manager.start(worker.worker_id)
        assert prepared.wait(10)
        before = runtime.history.read_history(worker.session_id)
        assert sum(e.type == "tool_called" for e in before) == 1
        assert not any(e.type in ("tool_dispatch_intent", "tool_result", "tool_error") for e in before)
        assert path.read_bytes() == b"before\n"
        if cancel:
            assert manager.cancel(worker.worker_id, reason="Cancel before dispatch").status == "cancellation_requested"
        release.set()
        final = manager.wait(worker.worker_id, timeout_seconds=15)
        rows = runtime.history.read_history(worker.session_id)
        select = lambda t: [e for e in rows if e.type == t]
        call = select("tool_called")[0]
        if cancel:
            assert path.read_bytes() == b"before\n", "tool dispatched after accepted cancellation"
            assert final.status == "canceled" and final.result is None
            assert not select("tool_dispatch_intent") and not select("tool_result")
            error, = select("tool_error")
            assert error.payload["call_id"] == call.payload["call_id"]
            assert error.payload["error_type"] == "ToolDispatchCancelled"
            assert error.payload["evidence"]["dispatch_started"] is False
            assert error.payload.get("tool_effect_outcome_uncertain") is not True
            assert len(model.requests) == 1
            assert len(select("turn_cancelled")) == 1 and not select("turn_finished")
            if kind == "external":
                assert adapter.calls == 0
        else:
            assert path.read_bytes() == expected
            assert final.status == "completed" and not select("turn_cancelled")
            receipt, = select("tool_result")
            intent, = select("tool_dispatch_intent")
            assert call.payload["call_id"] == intent.payload["call_id"] == receipt.payload["call_id"]
            if kind == "external":
                assert adapter.calls == 1
        assert not runtime.history.has_unresolved_tool_effect(worker.session_id)
        assert runtime.history.read_active_run(worker.session_id) is None
        assert manager.store.get(worker.worker_id).run_count == 1
    finally:
        release.set()
        manager.shutdown(wait=True)


def test_cancel_before_new_delegated_request_preserves_existing_request(make_config):
    from swaag.delegated_tools import DelegatedToolInputRequired
    from swaag.preemption import RunCancellationRequested
    from tests.test_delegated_tools import _tool

    runtime = AgentRuntime(make_config(), model_client=object())
    state = runtime.create_or_load_session()
    catalog = runtime.delegated_tools.bind_catalog(
        state.session_id, source="ag_ui", external_context_id="private-fixture",
        external_request_id="run-fixture", tools=[_tool()],
    )
    args = {"catalog": catalog, "spec": catalog.tools[0], "arguments": {"record_id": "fixture"}}
    cancelled = threading.Event()
    runtime.bind_tool_runtime_capability(state.session_id, "run_cancellation_check", cancelled.is_set)
    before = runtime.history.history_path(state.session_id).read_bytes()
    cancelled.set()
    with pytest.raises(RunCancellationRequested):
        runtime._request_delegated_tool(state, **args)
    assert runtime.delegated_tools.pending_call(state.session_id) is None
    assert runtime.history.history_path(state.session_id).read_bytes() == before

    cancelled.clear()
    with pytest.raises(DelegatedToolInputRequired):
        runtime._request_delegated_tool(state, **args)
    pending = runtime.delegated_tools.pending_call(state.session_id)
    assert pending is not None
    recorded = runtime.history.history_path(state.session_id).read_bytes()
    cancelled.set()
    with pytest.raises(DelegatedToolInputRequired):
        runtime._request_delegated_tool(state, **args)
    assert runtime.delegated_tools.pending_call(state.session_id) == pending
    assert runtime.history.history_path(state.session_id).read_bytes() == recorded
