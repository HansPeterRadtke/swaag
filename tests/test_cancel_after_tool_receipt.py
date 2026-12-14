"""Cancellation during real local tool execution, with deterministic model wire."""
import threading

import pytest

from swaag.runtime import AgentRuntime
from swaag.tools.builtin import CalculatorTool, WriteFileTool
from swaag.tools.registry import ToolRegistry
from swaag.workers import WorkerManager
from tests.test_agent_action_loop import FakeModelClient, _action


class HeldCalculator(CalculatorTool):
    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()

    def execute(self, validated_input, context):
        self.started.set()
        assert self.release.wait(15), "fixture gate did not release"
        return super().execute(validated_input, context)


@pytest.mark.parametrize("include_write,cancel", [(True, True), (False, True), (True, False)])
def test_cancel_after_durable_tool_receipt(make_config, tmp_path, include_write, cancel):
    target = tmp_path / "independent-marker.txt"
    target.write_bytes(b"before\n")
    calc = HeldCalculator()
    calls = [("calculator", {"expression": "7 * 9"})]
    if include_write:
        calls.append(("write_file", {"path": str(target), "content": "after\n", "create": False}))
    model = FakeModelClient([
        _action(message="Planned operations completed.", tool_calls=calls, continue_loop=True),
        _action(message="Finished the requested task."),
    ])
    cfg = make_config(model__context_limit=32_000,
                      tools__enabled=["calculator", "write_file"],
                      tools__allow_stateful_tools=True,
                      tools__allow_side_effect_tools=True,
                      runtime__completion_evaluation_enabled=False,
                      runtime__tool_timeout_seconds=20)
    rt = AgentRuntime(cfg, model_client=model,
                      tool_registry=ToolRegistry([calc, WriteFileTool()]))
    manager = WorkerManager(rt, max_workers=1)
    worker = manager.create("Calculate seven times nine and, if requested, replace the explicit fixture marker.")
    try:
        manager.start(worker.worker_id)
        assert calc.started.wait(10)
        before = rt.history.read_history(worker.session_id)
        assert sum(e.type == "tool_called" for e in before) == 1
        assert not any(e.type == "tool_result" for e in before)
        if cancel:
            assert manager.cancel(worker.worker_id, reason="Cancel while calculation is in flight").status == "cancellation_requested"
        calc.release.set()
        final = manager.wait(worker.worker_id, timeout_seconds=15)
        rows = rt.history.read_history(worker.session_id)
        started = [e for e in rows if e.type == "tool_called"]
        completed = [e for e in rows if e.type == "tool_result"]
        assert completed[0].payload["output"]["result"] == 63
        assert completed[0].payload["call_id"] == started[0].payload["call_id"]
        if cancel:
            assert target.read_bytes() == b"before\n", "unstarted write ran after cancellation"
            assert final.status == "canceled" and final.result is None
            assert len(model.requests) == 1 and len(started) == len(completed) == 1
            assert sum(e.type == "turn_cancelled" for e in rows) == 1
            assert not any(e.type == "turn_finished" for e in rows)
            assert not any(e.type == "assistant_progress" and
                           e.payload.get("delivery_phase") == "after_tool_receipts" for e in rows)
        else:
            assert target.read_bytes() == b"after\n"
            assert final.status == "completed" and len(started) == len(completed) == 2
            assert not any(e.type == "turn_cancelled" for e in rows)
        assert rt.history.read_active_run(worker.session_id) is None
        assert not rt.history.has_unresolved_tool_effect(worker.session_id)
        assert manager.store.get(worker.worker_id).run_count == 1
    finally:
        calc.release.set()
        manager.shutdown(wait=True)


def test_cancel_after_effectful_tool_receipt_preserves_actual_effect(make_config, tmp_path, monkeypatch):
    written, release = threading.Event(), threading.Event()

    first, second = tmp_path / "first-marker.txt", tmp_path / "second-marker.txt"
    first.write_bytes(b"first-before\n")
    second.write_bytes(b"second-before\n")
    writer = WriteFileTool()
    model = FakeModelClient([_action(tool_calls=[
        ("write_file", {"path": str(first), "content": "first-after\n", "create": False}),
        ("write_file", {"path": str(second), "content": "second-after\n", "create": False}),
    ], continue_loop=True), _action(message="Finished.")])
    cfg = make_config(model__context_limit=32_000, tools__enabled=["write_file"],
                      tools__allow_stateful_tools=True, tools__allow_side_effect_tools=True,
                      runtime__completion_evaluation_enabled=False,
                      runtime__tool_timeout_seconds=20)
    rt = AgentRuntime(cfg, model_client=model, tool_registry=ToolRegistry([writer]))
    original_record = rt.history.record_event

    def hold_first_receipt(state, event_type, payload, **kwargs):
        event = original_record(state, event_type, payload, **kwargs)
        if event_type == "tool_result" and not written.is_set():
            written.set()
            assert release.wait(15), "fixture receipt gate did not release"
        return event

    monkeypatch.setattr(rt.history, "record_event", hold_first_receipt)
    manager = WorkerManager(rt, max_workers=1)
    w = manager.create("Replace the two explicit fixture markers.")
    try:
        manager.start(w.worker_id)
        assert written.wait(10)
        assert first.read_bytes() == b"first-after\n"
        assert second.read_bytes() == b"second-before\n"
        assert manager.cancel(w.worker_id, reason="Cancel after first actual write").status == "cancellation_requested"
        release.set()
        final = manager.wait(w.worker_id, timeout_seconds=15)
        rows = rt.history.read_history(w.session_id)
        calls = [e for e in rows if e.type == "tool_called"]
        results = [e for e in rows if e.type == "tool_result"]
        intents = [e for e in rows if e.type == "tool_dispatch_intent"]
        assert final.status == "canceled" and final.result is None
        assert first.read_bytes() == b"first-after\n" and second.read_bytes() == b"second-before\n"
        assert len(calls) == len(results) == len(intents) == 1
        assert calls[0].payload["call_id"] == intents[0].payload["call_id"] == results[0].payload["call_id"]
        assert len(model.requests) == 1
        assert not rt.history.has_unresolved_tool_effect(w.session_id)
        assert sum(e.type == "turn_cancelled" for e in rows) == 1
        assert not any(e.type == "turn_finished" for e in rows)
    finally:
        release.set()
        manager.shutdown(wait=True)
