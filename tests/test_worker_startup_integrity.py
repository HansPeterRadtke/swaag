"""Private worker-store and canonical journal tests; no actual model/network."""
from __future__ import annotations

import json

import pytest

from swaag.history import HistoryCorruptionError
from swaag.runtime import AgentRuntime
from swaag.workers import WorkerManager
from tests.test_workers import _ObjectiveClient


class CountingClient(_ObjectiveClient):
    def __init__(self):
        self.calls = 0

    def send_completion(self, payload, **kwargs):
        self.calls += 1
        return super().send_completion(payload, **kwargs)


def new_worker(make_config):
    client = CountingClient()
    runtime = AgentRuntime(make_config(model__context_limit=32000), model_client=client)
    manager = WorkerManager(runtime, max_workers=1)
    return runtime, manager, manager.create("alpha objective"), client


def assert_failed(runtime, manager, worker, client, *, phase, kind, run_count):
    final = manager.wait(worker.worker_id, timeout_seconds=2)
    assert final.status == "failed" and final.completed_at
    assert final.run_count == run_count and final.result is None
    assert client.calls == 0
    assert runtime.history.read_active_run(worker.session_id) is None
    events = manager.store.events(worker.worker_id)
    last = events[-1]
    assert last.event_type == "worker_failed"
    assert last.payload["to_status"] == "failed"
    assert last.payload["startup_phase"] == phase
    assert last.payload["error_type"] == kind
    assert last.payload["startup_model_dispatch_started"] is False
    assert "PRIVATE_STARTUP" not in json.dumps([e.payload for e in events])
    fresh = WorkerManager(runtime, max_workers=1)
    try:
        assert fresh.wait(worker.worker_id, timeout_seconds=0).status == "failed"
        assert fresh.structured_output(worker.worker_id) is None
        assert fresh.store.events(worker.worker_id) == events
    finally:
        fresh.shutdown()


@pytest.mark.parametrize("damage", ["truncated_json", "changed_payload"])
def test_corrupt_canonical_history_fails_queued_worker(make_config, damage):
    runtime, manager, worker, client = new_worker(make_config)
    try:
        path = runtime.history.history_path(worker.session_id)
        original = path.read_bytes()
        if damage == "truncated_json":
            damaged = original + b'{"PRIVATE_STARTUP":'
        else:
            rows = original.splitlines()
            event = json.loads(rows[-1])
            event["payload"]["PRIVATE_STARTUP"] = "changed"
            rows[-1] = json.dumps(event).encode()
            damaged = b"\n".join(rows) + b"\n"
        path.write_bytes(damaged)
        manager.start(worker.worker_id)
        assert_failed(runtime, manager, worker, client, phase="history_verification",
                      kind="HistoryCorruptionError", run_count=0)
        assert path.read_bytes() == damaged
        with pytest.raises(HistoryCorruptionError):
            manager.resume(worker.worker_id)
        assert path.read_bytes() == damaged and client.calls == 0
    finally:
        manager.shutdown()


@pytest.mark.parametrize("phase,method,exception", [
    ("history_reconstruction", "rebuild_from_history", HistoryCorruptionError),
    ("capability_binding", "bind_tool_runtime_capability", OSError),
    ("history_verification", "has_unresolved_model_request", ValueError),
])
def test_initialization_failure_has_durable_terminal_record(make_config, monkeypatch, phase, method, exception):
    runtime, manager, worker, client = new_worker(make_config)
    try:
        path = runtime.history.history_path(worker.session_id)
        original = path.read_bytes()
        target = runtime if method == "bind_tool_runtime_capability" else runtime.history

        def fail(*args, **kwargs):
            raise exception("PRIVATE_STARTUP failure detail")

        monkeypatch.setattr(target, method, fail)
        manager.start(worker.worker_id)
        assert_failed(runtime, manager, worker, client, phase=phase,
                      kind=exception.__name__, run_count=0 if phase == "history_verification" else 1)
        assert path.read_bytes() == original
    finally:
        manager.shutdown()


def test_startup_error_cannot_overwrite_canceled_and_requeued_lifecycle(make_config, monkeypatch):
    runtime, manager, worker, client = new_worker(make_config)
    try:
        # Distinct later lifecycle with the same queued status and run count:
        # another dispatcher could already have accepted it.
        manager.store.transition(worker.worker_id, "queued", expected={"created"},
                                 event_type="worker_queued")
        path = runtime.history.history_path(worker.session_id)
        original = path.read_bytes()

        def changed(*args, **kwargs):
            manager.cancel(worker.worker_id, reason="separate owner cancellation")
            manager.store.transition(worker.worker_id, "queued", expected={"canceled"},
                                     event_type="worker_resumed")
            raise HistoryCorruptionError("PRIVATE_STARTUP earlier lifecycle")

        monkeypatch.setattr(manager, "_require_resumable_model_history", changed)
        manager._run_worker(worker.worker_id)
        latest = manager.store.get(worker.worker_id)
        assert latest.status == "queued" and latest.run_count == 0
        assert client.calls == 0 and path.read_bytes() == original
        assert manager.store.events(worker.worker_id)[-1].event_type == "worker_resumed"
    finally:
        manager.shutdown()


def test_successful_preflight_cannot_start_superseded_queue_lifecycle(make_config, monkeypatch):
    runtime, manager, worker, client = new_worker(make_config)
    try:
        manager.store.transition(worker.worker_id, "queued", expected={"created"},
                                 event_type="worker_queued")
        path = runtime.history.history_path(worker.session_id)
        original = path.read_bytes()

        def changed(*args, **kwargs):
            manager.cancel(worker.worker_id, reason="separate owner cancellation")
            manager.store.transition(worker.worker_id, "queued", expected={"canceled"},
                                     event_type="worker_resumed")

        monkeypatch.setattr(manager, "_require_resumable_model_history", changed)
        manager._run_worker(worker.worker_id)
        assert manager.store.get(worker.worker_id).status == "queued"
        assert manager.store.get(worker.worker_id).run_count == 0
        assert client.calls == 0 and path.read_bytes() == original
    finally:
        manager.shutdown()


def test_non_lifecycle_event_does_not_invalidate_startup(make_config, monkeypatch):
    runtime, manager, worker, client = new_worker(make_config)
    try:
        original = manager._require_resumable_model_history

        def preflight(*args, **kwargs):
            original(*args, **kwargs)
            manager.store.append_event(worker.worker_id, "worker_diagnostic", {"observed": True})

        monkeypatch.setattr(manager, "_require_resumable_model_history", preflight)
        manager.start(worker.worker_id)
        final = manager.wait(worker.worker_id, timeout_seconds=10)
        assert final.status == "completed" and final.result == "alpha complete"
        assert final.run_count == 1 and client.calls == 1
    finally:
        manager.shutdown()
