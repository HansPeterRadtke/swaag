"""Model-free fault injection for the receipt journal/queue commit boundary."""
import pytest

from swaag.history import HistoryCorruptionError, HistoryInvariantError
from tests.test_fast_foreground_reply import setup, fast


def test_reverted_queue_status_does_not_repeat_completed_receipt(make_config):
    service, runtime, client = setup(make_config, [
        fast("answer", "Original committed answer"),
        fast("answer", "Incorrect duplicate generation"),
    ])
    try:
        receipt = service._receive_orchestrator_message(
            "Original task", control_id="already_committed")
        first = service._process_orchestrator_receipt(receipt)
        sid = receipt["session_id"]
        assert first["answer"] == "Original committed answer"
        assert len(client.requests) == 1
        assert runtime.history.control_message_status(sid, "already_committed") == "processed"
        path = runtime.history.history_path(sid)
        original = path.read_bytes()
        # A local fixture emulates a stale queue-status restore. Original
        # canonical journal, receipt ID and accepted user text are unchanged.
        with runtime.history._sqlite_connect() as db:
            db.execute("UPDATE control_messages SET status='pending',processed_at=NULL "
                       "WHERE session_id=? AND control_id=?", (sid, "already_committed"))
            db.commit()
        try:
            replay = service._process_orchestrator_receipt(receipt)
        except (HistoryCorruptionError, HistoryInvariantError):
            pass  # explicit refusal is safe; no original may be regenerated
        else:
            assert replay == first
        assert len(client.requests) == 1
        assert path.read_bytes() == original
    finally:
        service.close()


def test_crash_after_processed_event_before_queue_update_is_not_fresh_receipt(make_config):
    service, runtime, client = setup(make_config, [
        fast("answer", "Original chosen answer"),
        fast("answer", "Incorrect fresh reexecution"),
    ])
    try:
        receipt = service._receive_orchestrator_message(
            "Original task", control_id="interrupted_commit")
        from unittest.mock import patch
        # Stop exactly at the real write-ahead/queue update boundary. There
        # is no terminal turn or tool effect yet; a new model dispatch must
        # not treat this receipt as an untouched user request.
        class ControlledCrash(RuntimeError):
            pass
        with patch.object(runtime.history, "mark_control_message_processed",
                          side_effect=ControlledCrash("injected post-journal crash")):
            with pytest.raises(ControlledCrash):
                service._process_orchestrator_receipt(receipt)
        sid = receipt["session_id"]
        assert len(client.requests) == 1
        events = runtime.history.read_history(sid)
        assert any(e.event_type == "control_message_processed"
                   and e.payload.get("control_id") == "interrupted_commit" for e in events)
        assert not any(e.event_type == "turn_finished" for e in events)
        assert runtime.history.control_message_status(sid, "interrupted_commit") == "pending"
        before = runtime.history.history_path(sid).read_bytes()
        # allow_resume=False represents a reconnect that may return an
        # already committed answer, but cannot start an interrupted action.
        with pytest.raises((HistoryCorruptionError, HistoryInvariantError, RuntimeError),
                           match="(?i)(receipt|recover|replay|pending|processed|interrupted)"):
            service._process_orchestrator_receipt(receipt, allow_resume=False)
        assert len(client.requests) == 1
        assert runtime.history.history_path(sid).read_bytes() == before
    finally:
        service.close()


def test_archived_identity_cannot_be_recreated_through_direct_store_create(tmp_path):
    from pathlib import Path
    from swaag.history import HistoryStore, recorded_model_replay_failure

    history = HistoryStore(tmp_path / "history")
    state = history.create(config_fingerprint="fixture", model_base_url="http://fixture")
    common = {"call_id": "original-call", "kind": "agent_action", "attempt": 1,
              "prompt_mode": "standard"}
    history.record_event(state, "model_request_sent", {
        **common, "request": {"prompt": "original"}, "budget_report": {},
    })
    original = history.record_event(state, "model_call_failed", {
        **common, "error": "unknown", "error_type": "ModelInferenceEffectUncertainError",
        "model_http_request_sent": "unknown", "terminal_control_ids": ["original_receipt"],
    })
    archive = history.archive_session(state.session_id, remove_active=True)
    shard = Path(archive["shard_path"])
    preserved = shard.read_bytes()
    assert not history.history_path(state.session_id).exists()
    # The lower-level explicit create API must enforce the same immutable
    # archived identity boundary as create_or_load and ordinary entrypoints.
    with pytest.raises((ValueError, HistoryInvariantError), match="(?i)(archive|immutable|existing)"):
        history.create(config_fingerprint="new", model_base_url="http://fixture",
                       session_id=state.session_id)
    assert not history.history_path(state.session_id).exists()
    assert shard.read_bytes() == preserved
    ref = recorded_model_replay_failure(history, state.session_id,
                                        control_id="original_receipt")
    assert ref is not None and ref.hash == original.hash


def test_stale_processed_queue_fences_later_fresh_receipt(make_config):
    service, runtime, client = setup(make_config, [
        fast("answer", "Original committed answer"),
        fast("answer", "Must not dispatch"),
    ])
    try:
        receipt = service._receive_orchestrator_message("First", control_id="first")
        service._process_orchestrator_receipt(receipt)
        sid = receipt["session_id"]
        with runtime.history._sqlite_connect() as db:
            db.execute("UPDATE control_messages SET status='pending',processed_at=NULL "
                       "WHERE session_id=? AND control_id=?", (sid, "first"))
            db.commit()
        later = service._receive_orchestrator_message("Later", control_id="later")
        original = runtime.history.history_path(sid).read_bytes()
        with pytest.raises(HistoryCorruptionError, match="canonical processed"):
            service._process_orchestrator_receipt(later)
        assert len(client.requests) == 1
        assert runtime.history.history_path(sid).read_bytes() == original
    finally:
        service.close()


def test_reconnect_cannot_dispatch_untouched_pending_receipt(make_config):
    service, runtime, client = setup(make_config, [fast("answer", "Authorized first dispatch")])
    try:
        receipt = service._receive_orchestrator_message("First", control_id="fresh")
        path = runtime.history.history_path(receipt["session_id"])
        original = path.read_bytes()
        with pytest.raises(RuntimeError, match="pending receipt"):
            service._process_orchestrator_receipt(receipt, allow_resume=False)
        assert not client.requests
        assert path.read_bytes() == original
        assert service._process_orchestrator_receipt(receipt)["answer"] == "Authorized first dispatch"
        assert len(client.requests) == 1
    finally:
        service.close()


def test_existing_active_identity_cannot_be_recreated(tmp_path):
    from swaag.history import HistoryStore
    history = HistoryStore(tmp_path / "history")
    original = history.create(config_fingerprint="fixture", model_base_url="http://fixture")
    before = history.history_path(original.session_id).read_bytes()
    with pytest.raises(HistoryInvariantError, match="Existing session identity"):
        history.create(config_fingerprint="new", model_base_url="http://fixture",
                       session_id=original.session_id)
    assert history.history_path(original.session_id).read_bytes() == before


def test_direct_turn_fences_stale_pending_control_before_dispatch(make_config):
    service, runtime, client = setup(make_config, [
        fast("answer", "Original committed answer"),
        fast("answer", "Must not dispatch"),
    ])
    try:
        receipt = service._receive_orchestrator_message("First", control_id="first")
        service._process_orchestrator_receipt(receipt)
        sid = receipt["session_id"]
        with runtime.history._sqlite_connect() as db:
            db.execute("UPDATE control_messages SET status='pending',processed_at=NULL "
                       "WHERE session_id=? AND control_id=?", (sid, "first"))
            db.commit()
        original = runtime.history.history_path(sid).read_bytes()
        state = runtime.history.rebuild_from_history(sid, write_projections=False)
        with pytest.raises(HistoryCorruptionError, match="canonical processed"):
            runtime.run_turn_in_session(state, "Later direct request")
        assert len(client.requests) == 1
        assert runtime.history.history_path(sid).read_bytes() == original
    finally:
        service.close()
