"""Private fixture regression of the worker admission/archival boundary."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

from swaag.session_lock import session_execution_lock
from tests.test_worker_queue_reservation import managers, block_first


def test_canceled_queued_worker_remains_owned_until_future_exits(make_config, monkeypatch):
    runtime, owner, peer = managers(make_config)
    first = owner.create("alpha objective")
    queued = owner.create("beta objective")
    entered, release = block_first(runtime, monkeypatch, first.session_id)
    try:
        owner.start(first.worker_id)
        assert entered.wait(5)
        owner.start(queued.worker_id)
        assert owner.cancel(queued.worker_id).status == "canceled"
        path = runtime.history.history_path(queued.session_id)
        original = path.read_bytes()
        assert runtime.history.read_active_run(queued.session_id) is None
        with pytest.raises(ValueError, match="owned"):
            peer.archive(queued.worker_id)
        assert path.read_bytes() == original
        assert peer.store.get(queued.worker_id).archived_at is None
        release.set()
        assert owner.wait(first.worker_id, timeout_seconds=10).status == "completed"
        owner.shutdown()
        before = runtime.history.read_history(queued.session_id)
        archived = peer.archive(queued.worker_id)
        assert archived.archived_at is not None
        assert not path.parent.exists()
        assert runtime.history.read_history(queued.session_id) == before
    finally:
        release.set()
        owner.shutdown()
        peer.shutdown()


@pytest.mark.parametrize("operation", ["start", "resume", "message", "attachment", "cancel"])
def test_archive_rejects_competing_worker_mutations_before_copy(
    make_config, monkeypatch, operation
):
    runtime, owner, peer = managers(make_config)
    worker = owner.create("alpha objective")
    if operation == "resume":
        owner.store.transition(worker.worker_id, "failed", expected={"created"})
    original_archive = runtime.history.archive_session
    path = runtime.history.history_path(worker.session_id)
    original = path.read_bytes()
    # A failing baseline must not start a model request in the competing
    # manager. Only the real store/lock/admission behavior is under test.
    monkeypatch.setattr(peer, "_submit", lambda _: None)

    def attempt():
        if operation == "start":
            return peer.start(worker.worker_id)
        if operation == "resume":
            return peer.resume(worker.worker_id, message="replacement control")
        if operation == "message":
            return peer.message(worker.worker_id, "pending owner control", resume_if_idle=False)
        if operation == "attachment":
            return peer.add_attachment(worker.worker_id, b"private fixture", original_name="fixture.txt")
        return peer.cancel(worker.worker_id)

    seen = []

    def competing_archive(session_id, *, remove_active):
        assert session_id == worker.session_id
        with pytest.raises(ValueError, match="lifecycle.*busy"):
            attempt()
        assert path.read_bytes() == original
        assert runtime.history.list_pending_control_messages(session_id) == []
        seen.append(session_id)
        return original_archive(session_id, remove_active=remove_active)

    monkeypatch.setattr(runtime.history, "archive_session", competing_archive)
    try:
        archived = owner.archive(worker.worker_id)
        assert seen == [worker.session_id]
        assert archived.archived_at is not None
        assert not path.parent.exists()
        assert runtime.history.read_history(worker.session_id)
    finally:
        owner.shutdown()
        peer.shutdown()


@pytest.mark.parametrize("entry", ["start", "resume"])
def test_archive_removal_to_worker_mark_is_fenced(make_config, monkeypatch, entry):
    runtime, owner, peer = managers(make_config)
    worker = owner.create("alpha objective")
    if entry == "resume":
        owner.store.transition(worker.worker_id, "failed", expected={"created"})
    path = runtime.history.history_path(worker.session_id)
    original = runtime.history.read_history(worker.session_id)
    mark = owner.store.mark_archived
    monkeypatch.setattr(peer, "_submit", lambda _: None)
    seen = []

    def delayed_mark(worker_id, **kwargs):
        assert not path.parent.exists()
        assert peer.store.get(worker_id).archived_at is None
        with ThreadPoolExecutor(max_workers=1) as executor:
            if entry == "start":
                future = executor.submit(peer.start, worker_id)
            else:
                future = executor.submit(peer.resume, worker_id, message="must not recreate archive")
            with pytest.raises(ValueError, match="lifecycle.*busy"):
                future.result(timeout=5)
        assert not path.parent.exists()
        seen.append(worker_id)
        return mark(worker_id, **kwargs)

    monkeypatch.setattr(owner.store, "mark_archived", delayed_mark)
    try:
        result = owner.archive(worker.worker_id)
        assert result.archived_at is not None
        assert seen == [worker.worker_id]
        assert runtime.history.read_history(worker.session_id) == original
    finally:
        owner.shutdown()
        peer.shutdown()


def test_archive_crash_gap_denies_new_queue_and_recovers_exact_archive(make_config, monkeypatch):
    runtime, owner, peer = managers(make_config)
    worker = owner.create("alpha objective")
    path = runtime.history.history_path(worker.session_id)
    original = runtime.history.read_history(worker.session_id)
    # This is the precise durable gap after a verified archive write and
    # removal of a newly created test journal, before the worker row mark.
    runtime.history.archive_session(worker.session_id, remove_active=True)
    assert not path.parent.exists()
    monkeypatch.setattr(peer, "_submit", lambda _: None)
    try:
        with pytest.raises(ValueError, match="active history"):
            peer.start(worker.worker_id)
        for operation in (
            lambda: peer.message(worker.worker_id, "late control"),
            lambda: peer.add_attachment(worker.worker_id, b"late attachment", original_name="late.txt"),
            lambda: peer.cancel(worker.worker_id),
        ):
            with pytest.raises(ValueError, match="active history"):
                operation()
        assert not path.parent.exists()
        assert peer.store.get(worker.worker_id).status == "created"
        assert owner.archive(worker.worker_id).archived_at is not None
        assert not path.parent.exists()
        assert runtime.history.read_history(worker.session_id) == original
        with pytest.raises(ValueError, match="archived"):
            peer.start(worker.worker_id)
    finally:
        owner.shutdown()
        peer.shutdown()


def test_archive_cannot_strand_pending_user_control(make_config):
    runtime, owner, peer = managers(make_config)
    worker = owner.create("alpha objective")
    owner.message(worker.worker_id, "unprocessed owner instruction", resume_if_idle=False)
    before = runtime.history.list_pending_control_messages(worker.session_id)
    assert len(before) == 1
    original = runtime.history.history_path(worker.session_id).read_bytes()
    try:
        with pytest.raises(ValueError, match="pending control"):
            peer.archive(worker.worker_id)
        assert runtime.history.history_path(worker.session_id).read_bytes() == original
        assert runtime.history.list_pending_control_messages(worker.session_id) == before
        assert peer.store.get(worker.worker_id).archived_at is None
    finally:
        owner.shutdown()
        peer.shutdown()


def test_archive_respects_direct_native_session_owner(make_config):
    runtime, owner, peer = managers(make_config)
    worker = owner.create("alpha objective")
    path = runtime.history.history_path(worker.session_id)
    original = path.read_bytes()
    try:
        with session_execution_lock(runtime.history, worker.session_id) as held:
            assert held
            with pytest.raises(ValueError, match="owned"):
                peer.archive(worker.worker_id)
            assert path.read_bytes() == original
        assert peer.archive(worker.worker_id).archived_at is not None
    finally:
        owner.shutdown()
        peer.shutdown()


def test_missing_source_does_not_override_existing_execution_owner(make_config):
    runtime, owner, peer = managers(make_config)
    worker = owner.create("alpha objective")
    path = runtime.history.history_path(worker.session_id)
    held_source = path.with_suffix(".held")
    try:
        with session_execution_lock(runtime.history, worker.session_id) as held:
            assert held
            path.rename(held_source)
            try:
                with pytest.raises(ValueError, match="owned"):
                    peer.archive(worker.worker_id)
                assert held_source.is_file()
                assert peer.store.get(worker.worker_id).archived_at is None
            finally:
                held_source.rename(path)
        assert peer.archive(worker.worker_id).archived_at is not None
    finally:
        owner.shutdown()
        peer.shutdown()


def test_archived_worker_rejects_stale_store_transition(make_config):
    runtime, owner, peer = managers(make_config)
    worker = owner.create("alpha objective")
    try:
        archived = owner.archive(worker.worker_id)
        before = owner.store.events(worker.worker_id)
        with pytest.raises(ValueError, match="archived"):
            peer.store.transition(worker.worker_id, "queued", expected={"created"})
        assert peer.store.get(worker.worker_id) == archived
        assert owner.store.events(worker.worker_id) == before
    finally:
        owner.shutdown()
        peer.shutdown()


def test_unknown_worker_does_not_allocate_lifecycle_lock(make_config):
    runtime, owner, peer = managers(make_config)
    try:
        with pytest.raises(FileNotFoundError):
            peer.archive("worker_unknown")
        assert not (peer.store.path.parent / "worker_lifecycle_locks").exists()
    finally:
        owner.shutdown()
        peer.shutdown()
