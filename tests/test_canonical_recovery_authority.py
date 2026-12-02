"""A damaged derived history index must not erase canonical no-replay evidence."""
import pytest
from swaag.history import HistoryStore, recorded_model_replay_failure


@pytest.mark.parametrize("damage", ["missing_dispatch", "false_pre_send", "missing_receipt_refusal"])
def test_canonical_recovery_does_not_trust_damaged_index(tmp_path, damage):
    history=HistoryStore(tmp_path/"history")
    state=history.create(config_fingerprint="fixture",model_base_url="http://fixture")
    common={"call_id":"original", "kind":"agent_action","attempt":1,"prompt_mode":"standard"}
    history.record_event(state,"model_request_sent",{
        **common,"request":{"prompt":"original"},"budget_report":{}})
    if damage=="false_pre_send":
        history.record_event(state,"model_call_failed",{
            **common,"error":"unknown","error_type":"ModelInferenceEffectUncertainError",
            "model_http_request_sent":"unknown","provider_effect_uncertain":True,
            "automatic_retry_suppressed":True,"terminal_control_ids":["receipt"]})
    elif damage=="missing_receipt_refusal":
        history.record_event(state,"model_call_failed",{
            **common,"error":"refusal","error_type":"ModelBackendSlotAdmissionError",
            "model_http_request_sent":False,"receipt_no_replay":True,
            "terminal_control_ids":["receipt"]})
    original=history.history_path(state.session_id).read_bytes()
    # Corrupt only the fixture's derived SQLite index. Never alter original
    # canonical history, an actual service, or another worker's database.
    with history._sqlite_connect() as db:
        if damage=="missing_dispatch":
            db.execute("DELETE FROM events WHERE session_id=? AND event_type='model_request_sent'",(state.session_id,))
        elif damage=="false_pre_send":
            db.execute("""UPDATE events SET payload_json=json_set(
                json_remove(payload_json,'$.provider_effect_uncertain','$.automatic_retry_suppressed'),
                '$.model_http_request_sent',json('false'))
                WHERE session_id=? AND event_type='model_call_failed'""",(state.session_id,))
        else:
            db.execute("DELETE FROM events WHERE session_id=? AND event_type='model_call_failed'",(state.session_id,))
        db.commit()
    reopened=HistoryStore(history.root)
    # Either the original safety decision survives or corruption is reported
    # explicitly; falsely clearing the fence is never permitted.
    from swaag.history import HistoryCorruptionError
    try:
        if damage=="missing_receipt_refusal":
            assert recorded_model_replay_failure(reopened,state.session_id,control_id="receipt") is not None
        else:
            assert reopened.has_unresolved_model_request(state.session_id)
    except HistoryCorruptionError:
        pass
    assert history.history_path(state.session_id).read_bytes()==original


def _record_dispatch(history, state, *, call_id="original"):
    common = {"call_id": call_id, "kind": "agent_action", "attempt": 1,
              "prompt_mode": "standard"}
    history.record_event(state, "model_request_sent", {
        **common, "request": {"prompt": "original private body"},
        "budget_report": {},
    })
    return common


def test_recovery_projection_reuses_only_verified_appends(tmp_path):
    from unittest.mock import patch
    from swaag.history import HistoryCorruptionError

    writer = HistoryStore(tmp_path / "history")
    state = writer.create(config_fingerprint="fixture", model_base_url="http://fixture")
    reader = HistoryStore(writer.root)
    assert not reader.has_unresolved_model_request(state.session_id)
    with patch.object(reader, "_iter_history_jsonl", wraps=reader._iter_history_jsonl) as scan:
        common = _record_dispatch(writer, state)
        assert reader.has_unresolved_model_request(state.session_id)
        writer.record_event(state, "model_response_received", {
            **common, "completion": {"text": "original private response"},
        })
        assert not reader.has_unresolved_model_request(state.session_id)
        assert not reader.has_unresolved_model_request(state.session_id)
        assert scan.call_count == 0
        path = writer.history_path(state.session_id)
        original = path.read_bytes()
        modified = original.replace(b"original private body", b"modified private body", 1)
        assert len(modified) == len(original) and modified != original
        path.write_bytes(modified)
        with pytest.raises(HistoryCorruptionError):
            reader.has_unresolved_model_request(state.session_id)


@pytest.mark.parametrize("damage", ["deleted_terminal", "altered_terminal"])
def test_corrupt_completed_receipt_index_cannot_cause_reexecution(make_config, damage):
    from swaag.history import HistoryCorruptionError
    from tests.test_fast_foreground_reply import setup, fast

    service, runtime, client = setup(make_config, [fast("answer", "Original committed answer")])
    try:
        receipt = service._receive_orchestrator_message("Original task", control_id="exact_receipt")
        original = service._process_orchestrator_receipt(receipt)
        assert original["answer"] == "Original committed answer"
        sid = receipt["session_id"]
        path = runtime.history.history_path(sid)
        before = path.read_bytes()
        with runtime.history._sqlite_connect() as db:
            if damage == "deleted_terminal":
                db.execute("DELETE FROM events WHERE session_id=? AND event_type='turn_finished'", (sid,))
            else:
                db.execute("""UPDATE events SET payload_json=json_set(
                    payload_json,'$.assistant_text','Forged answer')
                    WHERE session_id=? AND event_type='turn_finished'""", (sid,))
            db.commit()
        with pytest.raises(HistoryCorruptionError):
            service._process_orchestrator_receipt(receipt)
        assert len(client.requests) == 1
        assert path.read_bytes() == before
    finally:
        service.close()


def test_archived_recovery_source_verifies_exact_chain_and_count(tmp_path):
    import sqlite3
    from pathlib import Path
    from swaag.history import HistoryCorruptionError

    history = HistoryStore(tmp_path / "history")
    state = history.create(config_fingerprint="fixture", model_base_url="http://fixture")
    common = _record_dispatch(history, state)
    failure = history.record_event(state, "model_call_failed", {
        **common, "error": "unknown", "error_type": "ModelInferenceEffectUncertainError",
        "model_http_request_sent": "unknown", "provider_effect_uncertain": True,
        "automatic_retry_suppressed": True, "terminal_control_ids": ["receipt"],
    })
    archive = history.archive_session(state.session_id, remove_active=True)
    reopened = HistoryStore(history.root)
    assert reopened.has_unresolved_model_request(state.session_id)
    ref = recorded_model_replay_failure(reopened, state.session_id, control_id="receipt")
    assert ref.sequence == failure.sequence and ref.hash == failure.hash
    # Corrupt only the newly created private test archive, not original data.
    shard = Path(archive["shard_path"])
    shard.chmod(0o600)
    with sqlite3.connect(shard) as db:
        db.execute("DELETE FROM events WHERE sequence=?", (failure.sequence,))
        db.commit()
    with pytest.raises(HistoryCorruptionError):
        reopened.has_unresolved_model_request(state.session_id)


def test_archive_never_discards_unindexed_canonical_dispatch(tmp_path):
    from swaag.history import HistoryCorruptionError

    history = HistoryStore(tmp_path / "history")
    state = history.create(config_fingerprint="fixture", model_base_url="http://fixture")
    _record_dispatch(history, state)
    original = history.history_path(state.session_id).read_bytes()
    with history._sqlite_connect() as db:
        db.execute("DELETE FROM events WHERE session_id=? AND event_type='model_request_sent'",
                   (state.session_id,))
        db.commit()
    try:
        history.archive_session(state.session_id, remove_active=True)
    except HistoryCorruptionError:
        assert history.history_path(state.session_id).read_bytes() == original
    else:
        reopened = HistoryStore(history.root)
        assert reopened.has_unresolved_model_request(state.session_id)
        assert any(e.event_type == "model_request_sent"
                   for e in reopened.read_history(state.session_id))


def test_truncated_canonical_tail_is_not_a_valid_recovery_snapshot(tmp_path):
    from swaag.history import HistoryCorruptionError

    history = HistoryStore(tmp_path / "history")
    state = history.create(config_fingerprint="fixture", model_base_url="http://fixture")
    path = history.history_path(state.session_id)
    prefix = path.read_bytes()
    _record_dispatch(history, state)
    assert history.has_unresolved_model_request(state.session_id)
    path.write_bytes(prefix)
    with pytest.raises(HistoryCorruptionError):
        HistoryStore(history.root).has_unresolved_model_request(state.session_id)
