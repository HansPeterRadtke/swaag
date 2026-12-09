"""Actual worker and canonical stores, including rejected malformed slices."""
from contextlib import closing
from dataclasses import replace
import sqlite3

import pytest

from swaag.history import HistoryStore
from swaag.workers import WorkerStore


def fixture(tmp_path):
    history=HistoryStore(tmp_path)
    workers=WorkerStore(tmp_path)
    state=history.create(config_fingerprint="fixture",model_base_url="http://fixture")
    worker=workers.create(state.session_id,"Exact history fixture.")
    for i in range(3):
        history.record_event(state,"tool_called",{"tool_name":"fixture","tool_input":{"number":i}})
    return history,workers,worker,history.read_history(state.session_id)


def snapshot(workers):
    with closing(sqlite3.connect(workers.path.as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
        return {t:db.execute("SELECT * FROM "+t+" ORDER BY 1,2").fetchall()
                for t in ("worker_events","worker_history_cursors","worker_history_links")}


@pytest.mark.parametrize("damage",["missing_prefix","gap","reordered","mixed_session","broken_chain","duplicate"])
def test_worker_history_rejects_malformed_slice_atomically(tmp_path,damage):
    _,store,worker,events=fixture(tmp_path)
    if damage=="missing_prefix":source=events[1:]
    elif damage=="gap":source=[events[0],events[2]]
    elif damage=="reordered":source=[events[0],events[2],events[1]]
    elif damage=="mixed_session":source=[events[0],replace(events[1],session_id="other_session")]
    elif damage=="broken_chain":source=[events[0],replace(events[1],prev_hash="f"*64)]
    else:source=[events[0],events[1],events[1]]
    before=snapshot(store)
    with pytest.raises((ValueError,RuntimeError)):
        store.sync_history_references(worker.worker_id,worker.session_id,source)
    assert snapshot(store)==before and store.history_cursor(worker.worker_id)==0


@pytest.mark.parametrize("damage",["missing_link","changed_link","changed_event","wrong_cursor_session","beyond_cursor"])
def test_worker_history_rejects_inconsistent_existing_projection(tmp_path,damage):
    _,store,worker,events=fixture(tmp_path)
    store.sync_history_references(worker.worker_id,worker.session_id,events[:3])
    with closing(sqlite3.connect(store.path)) as db,db:
        if damage=="missing_link":
            db.execute("DELETE FROM worker_history_links WHERE history_sequence=2")
        elif damage=="changed_link":
            db.execute("UPDATE worker_history_links SET history_event_hash=?",("f"*64,))
        elif damage=="changed_event":
            db.execute("UPDATE worker_events SET payload_json='{}' WHERE event_type='worker_history_event'")
        elif damage=="wrong_cursor_session":
            db.execute("UPDATE worker_history_cursors SET session_id='other_session'")
        else:
            db.execute("UPDATE worker_history_cursors SET through_sequence=1")
    before=snapshot(store)
    with pytest.raises((ValueError,RuntimeError)):
        store.sync_history_references(worker.worker_id,worker.session_id,events)
    assert snapshot(store)==before


def test_overlapping_verified_batches_are_exactly_idempotent(tmp_path):
    _,store,worker,events=fixture(tmp_path)
    first=store.sync_history_references(worker.worker_id,worker.session_id,events[:3])
    assert len(first)==2 and store.history_cursor(worker.worker_id)==3
    later=store.sync_history_references(worker.worker_id,worker.session_id,events[1:])
    assert len(later)==1 and store.history_cursor(worker.worker_id)==4
    before=snapshot(store)
    assert store.sync_history_references(worker.worker_id,worker.session_id,events)==[]
    assert snapshot(store)==before
    assert [r[2] for r in before["worker_history_links"]]==[2,3,4]


def test_late_conflict_rolls_back_earlier_new_links(tmp_path):
    _,store,worker,events=fixture(tmp_path)
    store.sync_history_references(worker.worker_id,worker.session_id,events)
    # Simulate a damaged derived cursor and missing earlier links; the
    # later link is still present. No partial repair is allowed.
    with closing(sqlite3.connect(store.path)) as db,db:
        db.execute("UPDATE worker_history_cursors SET through_sequence=1")
        db.execute("DELETE FROM worker_history_links WHERE history_sequence IN (2,3)")
        db.execute("DELETE FROM worker_events WHERE event_type='worker_history_event' AND sequence IN (2,3)")
    before=snapshot(store)
    with pytest.raises(RuntimeError,match="beyond cursor"):
        store.sync_history_references(worker.worker_id,worker.session_id,events[1:])
    assert snapshot(store)==before
