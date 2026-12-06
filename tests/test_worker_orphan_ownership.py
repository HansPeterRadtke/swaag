"""Actual local worker threads and session locks, deterministic model fixture."""
import threading

from swaag.runtime import AgentRuntime
from swaag.workers import WorkerManager
from tests.test_workers import _ObjectiveClient


def test_reconciliation_preserves_worker_initializing_under_execution_lock(make_config, monkeypatch):
    runtime = AgentRuntime(make_config(model__context_limit=32000), model_client=_ObjectiveClient())
    manager = WorkerManager(runtime, max_workers=1)
    observer = WorkerManager(runtime, max_workers=1)
    worker = manager.create("alpha objective")
    entered = threading.Event()
    release = threading.Event()
    original = runtime.history.rebuild_from_history

    def blocking_rebuild(session_id, *args, **kwargs):
        if session_id == worker.session_id and threading.current_thread().name.startswith("swaag-worker"):
            entered.set()
            assert release.wait(10), "test must release startup"
        return original(session_id, *args, **kwargs)

    monkeypatch.setattr(runtime.history, "rebuild_from_history", blocking_rebuild)
    try:
        manager.start(worker.worker_id)
        assert entered.wait(5)
        assert manager.store.get(worker.worker_id).status == "working"
        assert runtime.history.read_active_run(worker.session_id) is None
        before = manager.store.events(worker.worker_id)
        # This second manager does not own the original local future. Only
        # actual session lock ownership distinguishes startup from an orphan.
        assert observer.reconcile_orphans() == []
        assert manager.store.get(worker.worker_id).status == "working"
        assert manager.store.events(worker.worker_id) == before
        release.set()
        result = manager.wait(worker.worker_id, timeout_seconds=10)
        assert result.status == "completed" and result.result == "alpha complete"
    finally:
        release.set()
        observer.shutdown()
        manager.shutdown()


def test_reconciliation_preserves_locally_submitted_queue_wait(make_config, monkeypatch):
    runtime = AgentRuntime(make_config(model__context_limit=32000), model_client=_ObjectiveClient())
    manager = WorkerManager(runtime, max_workers=1)
    first = manager.create("alpha objective")
    second = manager.create("beta objective")
    entered = threading.Event()
    release = threading.Event()
    original = runtime.history.rebuild_from_history

    def blocking_rebuild(session_id, *args, **kwargs):
        if session_id == first.session_id and threading.current_thread().name.startswith("swaag-worker"):
            entered.set()
            assert release.wait(10), "test must release startup"
        return original(session_id, *args, **kwargs)

    monkeypatch.setattr(runtime.history, "rebuild_from_history", blocking_rebuild)
    try:
        manager.start(first.worker_id)
        assert entered.wait(5)
        manager.start(second.worker_id)
        assert manager.store.get(second.worker_id).status == "queued"
        assert runtime.history.read_active_run(second.session_id) is None
        before = manager.store.events(second.worker_id)
        assert manager.reconcile_orphans() == []
        assert manager.store.get(second.worker_id).status == "queued"
        assert manager.store.events(second.worker_id) == before
        release.set()
        assert manager.wait(first.worker_id, timeout_seconds=10).status == "completed"
        result = manager.wait(second.worker_id, timeout_seconds=10)
        assert result.status == "completed" and result.result == "beta complete"
    finally:
        release.set()
        manager.shutdown()


def test_unowned_idle_working_state_still_recovers_as_failed(make_config):
    runtime = AgentRuntime(make_config(model__context_limit=32000), model_client=_ObjectiveClient())
    manager = WorkerManager(runtime, max_workers=1)
    worker = manager.create("alpha objective")
    try:
        manager.store.transition(worker.worker_id, "queued", expected={"created"},
                                 event_type="worker_queued")
        manager.store.transition(worker.worker_id, "working", expected={"queued"},
                                 increment_run_count=True, event_type="worker_started")
        assert runtime.history.read_active_run(worker.session_id) is None
        before = runtime.history.history_path(worker.session_id).read_bytes()
        result = manager.reconcile_orphans()
        assert len(result) == 1 and result[0].worker_id == worker.worker_id
        assert result[0].status == "failed"
        assert manager.reconcile_orphans() == []
        assert runtime.history.history_path(worker.session_id).read_bytes() == before
    finally:
        manager.shutdown()
