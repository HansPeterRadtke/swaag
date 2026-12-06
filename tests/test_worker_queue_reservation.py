"""Actual worker managers, native flock and deterministic local model clients."""
from __future__ import annotations

import contextvars
import threading
from collections import Counter

import pytest

from swaag.runtime import AgentRuntime
from swaag.session_lock import session_execution_lock
from swaag.workers import WorkerManager
from tests.test_workers import _ObjectiveClient


def managers(make_config, *, client=None):
    runtime = AgentRuntime(
        make_config(model__context_limit=32000),
        model_client=client or _ObjectiveClient(),
    )
    return runtime, WorkerManager(runtime, max_workers=1), WorkerManager(runtime, max_workers=1)


def block_first(runtime, monkeypatch, session_id):
    entered = threading.Event()
    release = threading.Event()
    original = runtime.history.rebuild_from_history

    def rebuild(target, *args, **kwargs):
        if target == session_id and threading.current_thread().name.startswith("swaag-worker"):
            entered.set()
            assert release.wait(15), "test must release the first worker"
        return original(target, *args, **kwargs)

    monkeypatch.setattr(runtime.history, "rebuild_from_history", rebuild)
    return entered, release


def test_independent_manager_preserves_real_queued_future(make_config, monkeypatch):
    runtime, owner, observer = managers(make_config)
    first = owner.create("alpha objective")
    second = owner.create("beta objective")
    entered, release = block_first(runtime, monkeypatch, first.session_id)
    try:
        owner.start(first.worker_id)
        assert entered.wait(5)
        owner.start(second.worker_id)
        assert owner.store.get(second.worker_id).status == "queued"
        assert runtime.history.read_active_run(second.session_id) is None
        before = owner.store.events(second.worker_id)
        assert observer.reconcile_orphans() == []
        assert observer.store.events(second.worker_id) == before
        with session_execution_lock(runtime.history, second.session_id, blocking=False) as acquired:
            assert not acquired
        release.set()
        assert owner.wait(first.worker_id, timeout_seconds=10).status == "completed"
        assert owner.wait(second.worker_id, timeout_seconds=10).result == "beta complete"
    finally:
        release.set()
        owner.shutdown()
        observer.shutdown()
    with session_execution_lock(runtime.history, second.session_id, blocking=False) as acquired:
        assert acquired


@pytest.mark.parametrize("entry", ["start", "resume", "control"])
def test_reserve_before_durable_queue_becomes_visible(make_config, monkeypatch, entry):
    runtime, owner, observer = managers(make_config)
    worker = owner.create("alpha objective")
    original = owner._submit
    seen = []

    def observe_before_submit(worker_id, *args, **kwargs):
        assert owner.store.get(worker_id).status == "queued"
        assert observer.reconcile_orphans() == []
        with session_execution_lock(runtime.history, worker.session_id, blocking=False) as acquired:
            assert not acquired
        seen.append(worker_id)
        return original(worker_id, *args, **kwargs)

    monkeypatch.setattr(owner, "_submit", observe_before_submit)
    try:
        if entry == "start":
            owner.start(worker.worker_id)
        elif entry == "resume":
            owner.store.transition(worker.worker_id, "failed", expected={"created"})
            owner.resume(worker.worker_id)
        else:
            runtime.history.enqueue_control_message(
                worker.session_id, "Proceed with alpha objective", source="worker_control"
            )
            owner.dispatch_pending_controls_for_session(worker.session_id)
        assert seen == [worker.worker_id]
        assert owner.wait(worker.worker_id, timeout_seconds=10).status == "completed"
    finally:
        owner.shutdown()
        observer.shutdown()


def test_executor_rejection_fails_own_queue_without_dispatch(make_config, monkeypatch):
    runtime, owner, observer = managers(make_config)
    worker = owner.create("alpha objective")
    original = runtime.history.history_path(worker.session_id).read_bytes()

    def reject(*args, **kwargs):
        raise RuntimeError("PRIVATE_EXECUTOR_FAILURE")

    monkeypatch.setattr(owner._executor, "submit", reject)
    try:
        with pytest.raises(RuntimeError, match="PRIVATE_EXECUTOR_FAILURE"):
            owner.start(worker.worker_id)
        failed = observer.store.get(worker.worker_id)
        assert failed.status == "failed" and failed.run_count == 0
        assert "PRIVATE_EXECUTOR_FAILURE" not in str(failed.error)
        assert runtime.history.history_path(worker.session_id).read_bytes() == original
        event = owner.store.events(worker.worker_id)[-1]
        assert event.payload["startup_phase"] == "executor_submission"
        assert event.payload["startup_model_dispatch_started"] is False
        with session_execution_lock(runtime.history, worker.session_id, blocking=False) as acquired:
            assert acquired
        assert observer.reconcile_orphans() == []
        observer.resume(worker.worker_id)
        assert observer.wait(worker.worker_id, timeout_seconds=10).result == "alpha complete"
    finally:
        owner.shutdown()
        observer.shutdown()


def test_superseded_queued_future_never_runs_new_submission_context(make_config, monkeypatch):
    submission = contextvars.ContextVar("test_submission", default="none")

    class Client(_ObjectiveClient):
        def __init__(self):
            self.calls = []

        def send_completion(self, payload, **kwargs):
            self.calls.append((submission.get(), "beta objective" in str(payload)))
            return super().send_completion(payload, **kwargs)

    client = Client()
    runtime, owner, observer = managers(make_config, client=client)
    first = owner.create("alpha objective")
    second = owner.create("beta objective")
    entered, release = block_first(runtime, monkeypatch, first.session_id)
    try:
        owner.start(first.worker_id)
        assert entered.wait(5)
        token = submission.set("original")
        try:
            owner.start(second.worker_id)
        finally:
            submission.reset(token)
        assert owner.cancel(second.worker_id).status == "canceled"
        token = submission.set("replacement")
        try:
            owner.resume(second.worker_id)
        finally:
            submission.reset(token)
        assert observer.reconcile_orphans() == []
        release.set()
        assert owner.wait(first.worker_id, timeout_seconds=10).status == "completed"
        assert owner.wait(second.worker_id, timeout_seconds=10).result == "beta complete"
        assert Counter(context for context, beta in client.calls if beta) == {"replacement": 1}
        assert owner.store.get(second.worker_id).run_count == 1
    finally:
        release.set()
        owner.shutdown()
        observer.shutdown()


def test_unowned_queued_record_still_fails_without_model_dispatch(make_config):
    runtime, owner, observer = managers(make_config)
    worker = owner.create("alpha objective")
    try:
        owner.store.transition(worker.worker_id, "queued", expected={"created"})
        original = runtime.history.history_path(worker.session_id).read_bytes()
        recovered = observer.reconcile_orphans()
        assert [x.worker_id for x in recovered] == [worker.worker_id]
        assert recovered[0].status == "failed" and recovered[0].run_count == 0
        assert runtime.history.history_path(worker.session_id).read_bytes() == original
    finally:
        owner.shutdown()
        observer.shutdown()


def test_deferred_executor_rejection_releases_exact_admission(make_config, monkeypatch):
    runtime, owner, observer = managers(make_config)
    first = owner.create("alpha objective")
    second = owner.create("beta objective")
    entered, release = block_first(runtime, monkeypatch, first.session_id)
    try:
        owner.start(first.worker_id)
        assert entered.wait(5)
        owner.start(second.worker_id)
        assert owner.cancel(second.worker_id).status == "canceled"
        owner.resume(second.worker_id)

        def reject(*args, **kwargs):
            raise RuntimeError("PRIVATE_DEFERRED_EXECUTOR_FAILURE")

        monkeypatch.setattr(owner._executor, "submit", reject)
        release.set()
        assert owner.wait(first.worker_id, timeout_seconds=10).status == "completed"
        assert owner.wait(second.worker_id, timeout_seconds=10).status == "failed"
        owner.shutdown()
        assert owner.store.get(second.worker_id).run_count == 0
        assert "PRIVATE_DEFERRED_EXECUTOR_FAILURE" not in str(owner.store.get(second.worker_id).error)
        assert owner.store.events(second.worker_id)[-1].payload["startup_phase"] == "executor_submission"
        assert observer.reconcile_orphans() == []
        with session_execution_lock(runtime.history, second.session_id, blocking=False) as acquired:
            assert acquired
    finally:
        release.set()
        owner.shutdown()
        observer.shutdown()


def test_shutdown_cancels_queued_future_without_leaking_session_lock(make_config, monkeypatch):
    runtime, owner, observer = managers(make_config)
    first = owner.create("alpha objective")
    second = owner.create("beta objective")
    entered, release = block_first(runtime, monkeypatch, first.session_id)
    try:
        owner.start(first.worker_id)
        assert entered.wait(5)
        owner.start(second.worker_id)
        owner.shutdown(wait=False)
        failed = observer.store.get(second.worker_id)
        assert failed.status == "failed" and failed.run_count == 0
        assert owner.store.events(second.worker_id)[-1].payload["startup_model_dispatch_started"] is False
        with session_execution_lock(runtime.history, second.session_id, blocking=False) as acquired:
            assert acquired
        release.set()
        assert owner.wait(first.worker_id, timeout_seconds=10).status == "completed"
        assert observer.reconcile_orphans() == []
    finally:
        release.set()
        owner.shutdown()
        observer.shutdown()


def test_other_manager_cannot_resume_still_owned_canceled_queue(make_config, monkeypatch):
    runtime, owner, observer = managers(make_config)
    first = owner.create("alpha objective")
    second = owner.create("beta objective")
    entered, release = block_first(runtime, monkeypatch, first.session_id)
    try:
        owner.start(first.worker_id)
        assert entered.wait(5)
        owner.start(second.worker_id)
        assert owner.cancel(second.worker_id).status == "canceled"
        with pytest.raises(ValueError, match="already owned"):
            observer.resume(second.worker_id, message="Must not enqueue while still owned")
        assert runtime.history.list_pending_control_messages(second.session_id) == []
        assert observer.store.get(second.worker_id).status == "canceled"
        release.set()
        owner.shutdown()
        assert observer.resume(second.worker_id).status == "queued"
        assert observer.wait(second.worker_id, timeout_seconds=10).result == "beta complete"
    finally:
        release.set()
        owner.shutdown()
        observer.shutdown()
