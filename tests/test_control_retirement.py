"""Model-free retirement and recovery checks on disposable control stores."""
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sqlite3
import threading
from unittest.mock import Mock

import pytest

from swaag import history as history_module
from swaag.communication import CommunicationService
from swaag.control_retirement import (
    ControlPayloadRetired, ControlRetirementIncomplete, RetiredControl,
)
from swaag.history import HistoryStore, HistoryInvariantError
from swaag.history_privacy import (
    ControlRetirementFence, PrivacyRestoreError,
    capture_control_retirement_fence, require_control_retirement_fence,
)
from swaag.orchestrator_stream import OrchestratorEventCursor
from swaag.session_lock import session_execution_lock
from swaag.utils import utc_now_iso

ERASE = "SYNTHETIC_RETIRED_COMMAND_975BE"
AUTHORITY = "SYNTHETIC_RETIRED_FORWARDED_AUTHORITY"
KEEP = "UNCHANGED_INDEPENDENT_CONTROL"
CID = "selected_control"


def create(tmp_path):
    store = HistoryStore(tmp_path / "history")
    state = store.create(config_fingerprint="fixture", model_base_url="http://fixture")
    return store, state


def enqueue(store, state, *, control_id=CID):
    return store.enqueue_control_message(state.session_id, ERASE,
        source="orchestrator_user", control_id=control_id,
        authority=[{"source_session_id":"session_other", "message":AUTHORITY}])


def acceptance(store, state, *, control_id=CID, message=ERASE):
    return store.record_event(state, "control_message_processed", {
        "control_id":control_id, "session_id":state.session_id, "message":message,
        "decision":{},
    })


def finish(store, state, status="processed"):
    receipt = enqueue(store, state)
    if status == "processed":
        store.record_event(state, "turn_started", {"turn_index":1, "user_text":ERASE})
        acceptance(store,state)
        store.record_event(state, "assistant_progress", {
            "control_id": CID, "action_index":0, "assistant_text":ERASE})
        store.record_event(state, "turn_finished", {
            "turn_index":1, "assistant_text":ERASE, "tool_steps":0, "budget_reports":[]})
        store.mark_control_message_processed(state.session_id,CID)
    else:
        assert store.cancel_pending_control_message(state.session_id,CID)
    return receipt


def row(store, cid=CID):
    with store._sqlite_connect() as db:
        return dict(db.execute("SELECT * FROM control_messages WHERE control_id=?",(cid,)).fetchone())


def backup(store, target):
    target.mkdir()
    with closing(sqlite3.connect(store.sqlite_history_path())) as src, closing(sqlite3.connect(target/"history.sqlite3")) as dst:
        src.backup(dst)


def test_delayed_ack_cannot_reverse_canceled_control(tmp_path):
    store,state=create(tmp_path)
    enqueue(store,state)
    assert store.cancel_pending_control_message(state.session_id,CID)
    with pytest.raises(HistoryInvariantError,match="canceled"):
        store.mark_control_message_processed(state.session_id,CID)
    with pytest.raises(HistoryInvariantError,match="durable receipt"):
        acceptance(store,state)
    assert store.control_message_status(state.session_id,CID)=="canceled"


def test_repeated_ack_preserves_original_processed_time_and_reconciles_file(tmp_path,monkeypatch):
    store,state=create(tmp_path)
    enqueue(store,state)
    monkeypatch.setattr(history_module,"utc_now_iso",lambda:"2026-01-01T00:00:00+00:00")
    store.mark_control_message_processed(state.session_id,CID)
    before=row(store)
    # A retry after a journal/queue-file interruption must preserve the outcome.
    processed=store.control_processed_dir(state.session_id)/(CID+".json")
    inbox=store.control_inbox_dir(state.session_id)/(CID+".json")
    os.replace(processed,inbox)
    monkeypatch.setattr(history_module,"utc_now_iso",lambda:"2026-01-02T00:00:00+00:00")
    store.mark_control_message_processed(state.session_id,CID)
    assert row(store)==before
    assert processed.is_file() and not inbox.exists()


@pytest.mark.parametrize("status",["processed","canceled"])
def test_terminal_retirement_preserves_identity_and_refuses_exact_replay(tmp_path,status):
    store,state=create(tmp_path)
    sid=state.session_id
    receipt=finish(store,state,status)
    keep=store.enqueue_control_message(sid,KEEP,control_id="retained_control")
    original=store.history_path(sid).read_bytes()
    before=row(store)
    retired=store.retire_terminal_control_payload(sid,CID,expected_status=status)
    assert retired==RetiredControl(sid,CID,status)
    peer=HistoryStore(store.root)
    after=row(peer)
    assert after=={**before,"message":"","source":"","authority_json":"[]","payload_retired":1}
    assert peer.control_message_status(sid,CID)==status
    assert peer.control_message_status(sid,"missing") is None
    assert [r["control_id"] for r in peer.list_pending_control_messages(sid)]==["retained_control"]
    assert [r["message"] for r in peer.list_authoritative_control_messages(sid)]==[KEEP]
    assert peer.retire_terminal_control_payload(sid,CID,expected_status=status)==retired
    assert not (peer.control_processed_dir(sid)/(CID+".json")).exists()
    assert not (peer.control_inbox_dir(sid)/(CID+".json")).exists()
    assert (peer.control_inbox_dir(sid)/"retained_control.json").is_file()
    assert peer.history_path(sid).read_bytes()==original
    assert peer.cancel_pending_control_message(sid,CID) is False
    cursor=OrchestratorEventCursor(peer,receipt)
    service=CommunicationService.__new__(CommunicationService)
    service.orchestrator_runtime=Mock(history=peer)
    service._load_orchestrator_state=Mock(side_effect=AssertionError("Must not load or execute"))
    for call in (
        lambda: enqueue(peer,state),
        lambda: peer.enqueue_control_message(sid,"new text",control_id=CID),
        lambda: peer.mark_control_message_processed(sid,CID),
        lambda: peer.require_unprocessed_control_ids(sid,[CID]),
        lambda: peer.orchestrator_delivery_anchor(sid,CID,replay_existing=True),
        lambda: acceptance(peer,state),
        lambda: cursor.poll(),
        lambda: cursor.caught_up(),
        lambda: service._process_orchestrator_receipt(receipt),
        lambda: list(service._receipt_recovery_events(peer,sid,CID)),
    ):
        with pytest.raises(ControlPayloadRetired):
            call()
    service._load_orchestrator_state.assert_not_called()
    assert peer.history_path(sid).read_bytes()==original


@pytest.mark.parametrize("damage",["pending","unverified_processed","wrong_message","duplicate_acceptance","canceled_after_commit"])
def test_retirement_requires_exact_terminal_original_evidence(tmp_path,damage):
    store,state=create(tmp_path)
    sid=state.session_id
    enqueue(store,state)
    if damage=="unverified_processed":
        store.mark_control_message_processed(sid,CID)
    elif damage=="wrong_message":
        acceptance(store,state,message="different")
        store.mark_control_message_processed(sid,CID)
    elif damage=="duplicate_acceptance":
        acceptance(store,state);acceptance(store,state)
        store.mark_control_message_processed(sid,CID)
    elif damage=="canceled_after_commit":
        acceptance(store,state)
        # Reproduce an earlier defective/obsolete restored queue without
        # using the corrected ordinary cancellation API.
        with store._sqlite_connect() as db:
            db.execute("UPDATE control_messages SET status='canceled' WHERE control_id=?", (CID,))
    status="canceled" if damage=="canceled_after_commit" else "processed"
    before=row(store)
    with pytest.raises(HistoryInvariantError):
        store.retire_terminal_control_payload(sid,CID,expected_status=status)
    assert row(store)==before


@pytest.mark.parametrize("damage",["wrong_identity","wrong_text","extra_field","symlink","hardlink","duplicate_json"])
def test_unsafe_legacy_copy_refused_before_retiring_database(tmp_path,damage):
    store,state=create(tmp_path)
    sid=state.session_id
    finish(store,state)
    path=store.control_processed_dir(sid)/(CID+".json")
    original=path.read_bytes()
    control=tmp_path/"independent.json"
    control.write_bytes(original)
    if damage=="symlink":
        path.unlink();path.symlink_to(control)
    elif damage=="hardlink":
        path.unlink();os.link(control,path)
    elif damage=="duplicate_json":
        path.write_bytes(b'{"control_id":"different",'+original.lstrip()[1:])
    else:
        p=json.loads(original)
        if damage=="wrong_identity":p["session_id"]="different_session"
        elif damage=="wrong_text":p["message"]="independent text"
        else:p["unknown_extra"]="unknown evidence"
        path.write_text(json.dumps(p))
    before=row(store)
    with pytest.raises(ControlRetirementIncomplete):
        store.retire_terminal_control_payload(sid,CID,expected_status="processed")
    assert row(store)==before
    assert os.path.lexists(path)
    assert control.read_bytes()==original


def test_retirement_rejects_live_session_and_active_run_marker(tmp_path):
    store,state=create(tmp_path)
    sid=state.session_id
    finish(store,state)
    locked=threading.Event()
    release=threading.Event()
    def hold():
        with session_execution_lock(HistoryStore(store.root),sid):
            locked.set()
            assert release.wait(5)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(hold)
        try:
            assert locked.wait(5)
            with pytest.raises(ControlRetirementIncomplete,match="quiescent"):
                store.retire_terminal_control_payload(sid,CID,expected_status="processed")
        finally: release.set()
        future.result(timeout=5)
    store.active_run_path(sid).write_text("{}")
    with pytest.raises(ControlRetirementIncomplete,match="active run"):
        store.retire_terminal_control_payload(sid,CID,expected_status="processed")
    assert row(store)["payload_retired"]==0


def test_interrupted_cleanup_fences_replay_and_can_be_reconciled(tmp_path,monkeypatch):
    store,state=create(tmp_path)
    sid=state.session_id
    finish(store,state)
    path=store.control_processed_dir(sid)/(CID+".json")
    with monkeypatch.context() as patch:
        patch.setattr(history_module,"remove_verified_projection",
                      Mock(side_effect=ControlRetirementIncomplete("simulated crash after durable retirement")))
        with pytest.raises(ControlRetirementIncomplete,match="simulated crash"):
            store.retire_terminal_control_payload(sid,CID,expected_status="processed")
    peer=HistoryStore(store.root)
    assert row(peer)["payload_retired"]==1 and row(peer)["message"]==""
    assert ERASE in path.read_text()
    with pytest.raises(ControlPayloadRetired):
        enqueue(peer,state)
    with pytest.raises(PrivacyRestoreError,match="incomplete"):
        capture_control_retirement_fence(store.root)
    # Reappearance in the legacy inbox cannot be imported by ordinary reads.
    inbox=peer.control_inbox_dir(sid)/(CID+".json")
    inbox.write_bytes(path.read_bytes())
    with pytest.raises(ControlPayloadRetired):
        peer.list_pending_control_messages(sid)
    assert inbox.exists()
    retired=peer.retire_terminal_control_payload(sid,CID,expected_status="processed")
    assert not inbox.exists() and not path.exists()
    assert capture_control_retirement_fence(store.root).retired_controls==(retired,)


def test_retired_control_sql_fences_legacy_writer_replace_and_delete(tmp_path):
    store,state=create(tmp_path)
    sid=state.session_id
    finish(store,state)
    store.retire_terminal_control_payload(sid,CID,expected_status="processed")
    before=row(store)
    with sqlite3.connect(store.sqlite_history_path()) as db:
        for query in (
            "UPDATE control_messages SET message='RESTORED' WHERE control_id=?",
            "UPDATE control_messages SET authority_json='[1]' WHERE control_id=?",
            "UPDATE control_messages SET source='legacy' WHERE control_id=?",
            "UPDATE control_messages SET status='pending' WHERE control_id=?",
            "UPDATE control_messages SET payload_retired=0 WHERE control_id=?",
            "UPDATE control_messages SET processed_at='new' WHERE control_id=?",
            "DELETE FROM control_messages WHERE control_id=?",
            """INSERT OR REPLACE INTO control_messages(control_id,session_id,message,source,created_at)
                VALUES(?,'other_session','old','legacy','old')""",
        ):
            with pytest.raises(sqlite3.IntegrityError,match="retired control"):
                db.execute(query,(CID,))
    assert row(store)==before


def test_independent_restore_fence_checks_database_and_projection_copies(tmp_path):
    store,state=create(tmp_path)
    sid=state.session_id
    finish(store,state)
    old=tmp_path/"old_backup";backup(store,old)
    original=(store.control_processed_dir(sid)/(CID+".json")).read_bytes()
    retired=store.retire_terminal_control_payload(sid,CID,expected_status="processed")
    fence=capture_control_retirement_fence(store.root)
    assert fence==ControlRetirementFence((retired,))
    encoded=json.dumps(fence.to_payload())
    assert ERASE not in encoded and AUTHORITY not in encoded
    expected=ControlRetirementFence.from_payload(json.loads(encoded))
    with pytest.raises(PrivacyRestoreError,match="restore retired"):
        require_control_retirement_fence(old,expected)
    good=tmp_path/"new_backup";backup(store,good)
    require_control_retirement_fence(good,expected)
    stale=good/sid/"control_processed"/(CID+".json")
    stale.parent.mkdir(parents=True)
    stale.write_bytes(original)
    with pytest.raises(PrivacyRestoreError,match="incomplete"):
        require_control_retirement_fence(good,expected)
    stale.unlink()
    with closing(sqlite3.connect(good/"history.sqlite3")) as db, db:
        db.execute("DROP TRIGGER retired_control_immutable_insert")
    with pytest.raises(PrivacyRestoreError,match="write fences"):
        require_control_retirement_fence(good,expected)
    missing=tmp_path/"missing"
    with pytest.raises(PrivacyRestoreError):
        require_control_retirement_fence(missing,expected)
    assert not missing.exists()


def test_restore_manifest_rejects_extra_payload_duplicate_and_bad_identity():
    base={"version":1,"retired_controls":[{"session_id":"session_fixture","control_id":CID,"status":"processed"}]}
    with pytest.raises(ValueError):
        ControlRetirementFence.from_payload({**base,"message":ERASE})
    with pytest.raises(ValueError):
        ControlRetirementFence.from_payload({**base,"retired_controls":base["retired_controls"]*2})
    with pytest.raises(ValueError):
        ControlRetirementFence.from_payload({"version":1,"retired_controls":[
            {"session_id":"../unsafe","control_id":CID,"status":"processed"}]})


@pytest.mark.parametrize("event_type",["control_message_processed","agent_question_revision_rejected"])
def test_cancellation_after_original_acceptance_before_ack_is_refused(tmp_path,event_type):
    store,state=create(tmp_path)
    sid=state.session_id
    enqueue(store,state)
    if event_type=="control_message_processed":
        acceptance(store,state)
    else:
        store.record_event(state,event_type,{"control_id":CID,"reason":"fixture"})
    before=store.history_path(sid).read_bytes()
    with pytest.raises(HistoryInvariantError,match="original acceptance evidence"):
        HistoryStore(store.root).cancel_pending_control_message(sid,CID)
    assert store.control_message_status(sid,CID)=="pending"
    assert store.history_path(sid).read_bytes()==before
    assert (store.control_inbox_dir(sid)/(CID+".json")).is_file()


def test_cancellation_and_acceptance_share_the_same_commit_lock(tmp_path,monkeypatch):
    store,state=create(tmp_path)
    sid=state.session_id
    enqueue(store,state)
    entered=threading.Event()
    release=threading.Event()
    checked=threading.Event()
    real_append=store._append_event
    def gated_append(*args):
        entered.set()
        assert release.wait(5)
        return real_append(*args)
    monkeypatch.setattr(store,"_append_event",gated_append)
    peer=HistoryStore(store.root)
    def cancel():
        checked.set()
        return peer.cancel_pending_control_message(sid,CID)
    with ThreadPoolExecutor(max_workers=2) as pool:
        append=pool.submit(acceptance,store,state)
        try:
            assert entered.wait(5)
            cancellation=pool.submit(cancel)
            assert checked.wait(5)
        finally:
            release.set()
        append.result(timeout=5)
        with pytest.raises(HistoryInvariantError,match="original acceptance evidence"):
            cancellation.result(timeout=5)
    assert peer.control_message_status(sid,CID)=="pending"


def test_unavailable_cataloged_archive_never_authorizes_cancellation(tmp_path):
    from swaag.history import HistoryCorruptionError
    store,state=create(tmp_path)
    sid=state.session_id
    enqueue(store,state)
    acceptance(store,state)
    archived=store.archive_session(sid,remove_active=True)
    path=Path(archived["shard_path"])
    path.rename(path.with_suffix(".missing-fixture"))
    assert not store.history_path(sid).exists()
    assert store._sqlite_complete_through(sid)==0
    before=row(store)
    with pytest.raises(HistoryCorruptionError,match="acceptance source is missing"):
        store.cancel_pending_control_message(sid,CID)
    assert row(store)==before


def test_queue_before_journal_can_still_be_canceled(tmp_path):
    store=HistoryStore(tmp_path/"history")
    sid="not_created_yet"
    store.enqueue_control_message(sid,ERASE,control_id=CID)
    assert store.cancel_pending_control_message(sid,CID)
    assert store.control_message_status(sid,CID)=="canceled"
    assert not store.history_path(sid).exists()


def test_cataloged_archive_acceptance_blocks_pending_cancel(tmp_path):
    store,state=create(tmp_path)
    sid=state.session_id
    enqueue(store,state)
    acceptance(store,state)
    store.archive_session(sid,remove_active=True)
    with pytest.raises(HistoryInvariantError,match="original acceptance evidence"):
        store.cancel_pending_control_message(sid,CID)
    assert store.control_message_status(sid,CID)=="pending"
