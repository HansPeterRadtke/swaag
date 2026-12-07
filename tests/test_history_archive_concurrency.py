"""Actual cooperating stores and native locks, using disposable histories only."""
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from pathlib import Path
import shutil
import threading

import pytest

from swaag.history import HistoryStore, HistoryInvariantError
from swaag.session_lock import session_execution_lock
from tests.test_worker_queue_reservation import managers


def create(tmp_path):
    store = HistoryStore(tmp_path / "history")
    state = store.create(config_fingerprint="fixture", model_base_url="http://fixture")
    return store, state


def message(store, state, text="new independent observation"):
    return store.record_event(state, "error", {
        "operation": "private_fixture", "error": text, "error_type": "Test",
    })


def test_direct_archive_refuses_other_execution_owner(tmp_path):
    store, state = create(tmp_path)
    peer = HistoryStore(store.root)
    path = store.history_path(state.session_id)
    before = path.read_bytes()
    with session_execution_lock(store, state.session_id):
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(peer.archive_session, state.session_id, remove_active=True)
            with pytest.raises(RuntimeError, match="owned"):
                future.result(timeout=5)
        assert path.read_bytes() == before
    assert peer.archive_session(state.session_id, remove_active=True)["event_count"] == 1


def test_direct_archive_preserves_unaccepted_pending_control(tmp_path):
    store, state = create(tmp_path)
    sid = state.session_id
    receipt = store.enqueue_control_message(sid, "do not lose this", control_id="new_control")
    before = store.history_path(sid).read_bytes()
    with pytest.raises((ValueError, RuntimeError), match="pending control"):
        store.archive_session(sid, remove_active=True)
    assert store.history_path(sid).read_bytes() == before
    assert store.control_message_status(sid, receipt["control_id"]) == "pending"
    assert store.cancel_pending_control_message(sid, receipt["control_id"])
    assert store.archive_session(sid, remove_active=True)["event_count"] == 1


@pytest.mark.parametrize("operation", ["enqueue", "event", "active_marker"])
def test_removed_archive_never_recreates_active_session(tmp_path, operation):
    store, state = create(tmp_path)
    sid = state.session_id
    original = store.read_history(sid)
    archive = store.archive_session(sid, remove_active=True)
    shard = Path(archive["shard_path"])
    before = shard.read_bytes()
    peer = HistoryStore(store.root)
    if operation == "enqueue":
        action = lambda: peer.enqueue_control_message(sid, "late", control_id="late")
    elif operation == "event":
        action = lambda: message(peer, state)
    else:
        action = lambda: peer.set_active_run(sid, run_id="late", user_text="late")
    with pytest.raises((ValueError, RuntimeError), match="(?i)archived"):
        action()
    assert not store.history_path(sid).parent.exists()
    assert store.control_message_status(sid, "late") is None
    assert shard.read_bytes() == before
    assert peer.read_history(sid) == original


@pytest.mark.parametrize("kind", ["control", "event"])
def test_final_archive_removal_fences_concurrent_writer(tmp_path, monkeypatch, kind):
    store, state = create(tmp_path)
    sid = state.session_id
    peer = HistoryStore(store.root)
    stale = peer.rebuild_from_history(sid)
    target = store.history_path(sid).parent
    original = store.read_history(sid)
    real_remove = shutil.rmtree
    started = threading.Event()
    futures = []

    def competing():
        started.set()
        if kind == "control":
            return peer.enqueue_control_message(sid, "late control", control_id="late")
        return message(peer, stale)

    with ThreadPoolExecutor(max_workers=1) as pool:
        def gated_remove(path, *args, **kwargs):
            if Path(path) == target:
                future = pool.submit(competing)
                futures.append(future)
                assert started.wait(5)
                # The writer begins while the original still exists and
                # after archive's final source check and SQL index removal.
                # It must not complete before the archival boundary closes.
                with pytest.raises(TimeoutError):
                    future.result(timeout=0.25)
            return real_remove(path, *args, **kwargs)
        monkeypatch.setattr(shutil, "rmtree", gated_remove)
        archive = store.archive_session(sid, remove_active=True)
        assert len(futures) == 1
        with pytest.raises((ValueError, RuntimeError), match="(?i)archived"):
            futures[0].result(timeout=5)
    assert not target.exists()
    assert store.control_message_status(sid, "late") is None
    assert peer.read_history(sid) == original
    assert archive["event_count"] == len(original)


def test_worker_archive_serializes_direct_ingress_after_pending_check(make_config, monkeypatch):
    runtime, owner, peer = managers(make_config)
    worker = owner.create("private fixture objective")
    sid = worker.session_id
    history = runtime.history
    independent = HistoryStore(history.root)
    original_archive = history.archive_session
    original = history.read_history(sid)
    started = threading.Event()
    futures = []
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            def enqueue():
                started.set()
                return independent.enqueue_control_message(sid, "late control", control_id="late")
            def gated_archive(ref, **kwargs):
                future = pool.submit(enqueue)
                futures.append(future)
                assert started.wait(5)
                with pytest.raises(TimeoutError):
                    future.result(timeout=0.25)
                return original_archive(ref, **kwargs)
            monkeypatch.setattr(history, "archive_session", gated_archive)
            assert owner.archive(worker.worker_id).archived_at
            assert len(futures) == 1
            with pytest.raises((ValueError, RuntimeError), match="(?i)archived"):
                futures[0].result(timeout=5)
        assert not history.history_path(sid).parent.exists()
        assert independent.control_message_status(sid, "late") is None
        assert history.read_history(sid) == original
    finally:
        owner.shutdown()
        peer.shutdown()


def test_stale_orphan_snapshot_does_not_recreate_archived_directory(make_config, monkeypatch):
    runtime, owner, peer = managers(make_config)
    worker = owner.create("private fixture objective")
    sid = worker.session_id
    owner.store.transition(worker.worker_id, "queued", expected={"created"})
    stale = owner.store.get(worker.worker_id)
    owner.store.transition(worker.worker_id, "canceled", expected={"queued"})
    owner.archive(worker.worker_id)
    before = owner.store.events(worker.worker_id)
    try:
        monkeypatch.setattr(peer.store, "list", lambda **kwargs: [stale])
        assert peer.reconcile_orphans() == []
        assert not runtime.history.history_path(sid).parent.exists()
        assert owner.store.events(worker.worker_id) == before
    finally:
        owner.shutdown()
        peer.shutdown()


def test_two_direct_archives_share_one_stable_boundary(tmp_path, monkeypatch):
    store, state = create(tmp_path)
    sid = state.session_id
    peer = HistoryStore(store.root)
    target = store.history_path(sid).parent
    original = store.read_history(sid)
    real_remove = shutil.rmtree
    started = threading.Event()
    calls = []

    with ThreadPoolExecutor(max_workers=1) as pool:
        def competing():
            started.set()
            return peer.archive_session(sid, remove_active=True)

        def gated_remove(path, *args, **kwargs):
            if Path(path) == target:
                future = pool.submit(competing)
                calls.append(future)
                assert started.wait(5)
                with pytest.raises(TimeoutError):
                    future.result(timeout=0.25)
            return real_remove(path, *args, **kwargs)

        monkeypatch.setattr(shutil, "rmtree", gated_remove)
        first = store.archive_session(sid, remove_active=True)
        assert len(calls) == 1
        second = calls[0].result(timeout=5)
    assert second["shard_path"] == first["shard_path"]
    assert second["archived_at"] == first["archived_at"]
    assert peer.read_history(sid) == original
    assert not target.exists()


def test_direct_archive_before_worker_reservation_cannot_recreate_source(make_config, monkeypatch):
    from swaag import workers as worker_module

    runtime, owner, peer = managers(make_config)
    worker = owner.create("private fixture objective")
    sid = worker.session_id
    original = runtime.history.read_history(sid)
    reserve = worker_module.try_reserve_session_execution
    calls = []

    def competing(history, session_id):
        assert session_id == sid
        calls.append(history.archive_session(sid, remove_active=True))
        return reserve(history, session_id)

    monkeypatch.setattr(worker_module, "try_reserve_session_execution", competing)
    try:
        with pytest.raises(ValueError, match="active history"):
            owner.start(worker.worker_id)
        assert len(calls) == 1
        assert owner.store.get(worker.worker_id).status == "created"
        assert not runtime.history.history_path(sid).parent.exists()
        assert runtime.history.read_history(sid) == original
        assert peer.archive(worker.worker_id).archived_at
    finally:
        owner.shutdown()
        peer.shutdown()


@pytest.mark.parametrize("damage", ["nonempty", "hardlink", "symlink", "public_mode"])
def test_stable_lock_refuses_unsafe_existing_metadata(tmp_path, damage):
    from swaag.session_lock import SESSION_CONTROL_LOCK_DIRECTORY

    store, state = create(tmp_path)
    sid = state.session_id
    lock = store.root / SESSION_CONTROL_LOCK_DIRECTORY / sid
    assert lock.is_file() and lock.stat().st_size == 0
    before = store.history_path(sid).read_bytes()
    target = tmp_path / "independent"
    target.write_bytes(b"private fixture content")
    if damage == "nonempty":
        lock.write_bytes(b"must not truncate")
    elif damage == "public_mode":
        lock.chmod(0o644)
    else:
        lock.unlink()
        if damage == "hardlink":
            # Use an empty target to test link-count, not nonempty refusal.
            target.write_bytes(b"")
            target.chmod(0o600)
            lock.hardlink_to(target)
        else:
            lock.symlink_to(target)
    target_before = target.read_bytes()
    with pytest.raises((OSError, RuntimeError)):
        message(store, state)
    assert store.history_path(sid).read_bytes() == before
    assert target.read_bytes() == target_before
    if damage == "nonempty":
        assert lock.read_bytes() == b"must not truncate"


def test_precreation_control_remains_supported(tmp_path):
    store = HistoryStore(tmp_path / "history")
    receipt = store.enqueue_control_message("future_session", "original", control_id="early")
    state = store.create(config_fingerprint="fixture", model_base_url="http://fixture",
                         session_id="future_session")
    assert receipt["status"] == "pending"
    assert store.list_pending_control_messages(state.session_id)[0]["message"] == "original"


@pytest.mark.parametrize("damage", ["nonempty", "foreign", "symlink"])
def test_original_review_refuses_unaccounted_stable_lock_metadata(tmp_path, damage):
    from swaag.session_lock import SESSION_CONTROL_LOCK_DIRECTORY
    from swaag.history_deletion_admission import CompositeDeletionError
    from swaag.history_deletion_review import _source_stamps
    from tests.test_history_deletion_review import build_original

    root, review, *_ = build_original(tmp_path)
    sid = review["session_id"]
    directory = root / SESSION_CONTROL_LOCK_DIRECTORY
    lock = directory / sid
    assert lock in _source_stamps(root, sid)
    if damage == "nonempty":
        lock.write_bytes(b"not mechanical metadata")
    elif damage == "foreign":
        (directory / "another_session").touch(mode=0o600)
    else:
        lock.unlink()
        lock.symlink_to(root / sid / "complete_history.jsonl")
    with pytest.raises(CompositeDeletionError):
        _source_stamps(root, sid)
