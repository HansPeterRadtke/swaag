"""Isolated regressions for canonical history append authority."""
from dataclasses import asdict, replace
import pytest
from swaag.events import compute_event_hash
from swaag.history import HistoryStore, HistoryCorruptionError, HistoryInvariantError
from swaag.utils import stable_json_dumps


def record(store, state, text):
    return store.record_event(state, "error", {
        "operation": "fixture", "error_type": "Test", "error": text,
    })


def test_same_sequence_stale_writer_cannot_break_original_chain(tmp_path):
    store = HistoryStore(tmp_path/"history")
    state = store.create(config_fingerprint="fixture", model_base_url="http://fixture")
    record(store,state,"ORIGINAL")
    path=store.history_path(state.session_id)
    original=path.read_bytes()
    state.last_event_hash="0"*64
    with pytest.raises(HistoryInvariantError):
        record(store, state, "STALE_APPEND")
    assert path.read_bytes()==original, "same sequence but wrong previous source hash must never append"


def test_rewritten_synthetic_source_cannot_be_extended_by_old_state(tmp_path):
    store=HistoryStore(tmp_path/"history")
    stale=store.create(config_fingerprint="fixture", model_base_url="http://fixture")
    original=record(store,stale,"ORIGINAL_SYNTHETIC")
    # Simulate a future authorized source revision on a disposable journal.
    # This is not a deletion feature or a claim that arbitrary rewriting is allowed.
    rows=store.read_history(stale.session_id)
    replacement=replace(original,payload={**original.payload,"error":"REPLACED_SYNTHETIC"},hash="")
    replacement.hash=compute_event_hash(replacement)
    rows[-1]=replacement
    path=store.history_path(stale.session_id)
    path.write_text("".join(stable_json_dumps(asdict(e))+"\n" for e in rows))
    with store._sqlite_connect() as db:
        db.execute("DELETE FROM events_fts WHERE session_id=?",(stale.session_id,))
        db.execute("DELETE FROM events WHERE session_id=?",(stale.session_id,))
        for event in rows:store._sqlite_insert_event(db,event)
    before=path.read_bytes()
    with pytest.raises(HistoryInvariantError):
        record(store, stale, "STALE_APPEND")
    assert path.read_bytes() == before, "stale prior history state must not extend replaced chain"
    fresh = store.rebuild_from_history(stale.session_id)
    appended = record(store, fresh, "FRESH_APPEND")
    assert appended.prev_hash == replacement.hash
    assert store.read_history(stale.session_id) == [*rows, appended]


def test_corrupt_index_tail_cannot_authorize_new_append(tmp_path):
    store=HistoryStore(tmp_path/"history")
    state=store.create(config_fingerprint="fixture",model_base_url="http://fixture")
    tail=record(store,state,"ORIGINAL")
    path=store.history_path(state.session_id);before=path.read_bytes()
    with store._sqlite_connect() as db:
        db.execute("UPDATE events SET event_hash=? WHERE session_id=? AND sequence=?",("0"*64,state.session_id,tail.sequence))
    with pytest.raises(HistoryCorruptionError):
        record(store, state, "APPEND_WHILE_INDEX_CORRUPT")
    assert path.read_bytes()==before


@pytest.mark.parametrize("damage", ["missing_index_tail", "truncated_source", "cursor_ahead"])
def test_inconsistent_tail_is_not_extended(tmp_path, damage):
    store = HistoryStore(tmp_path / "history")
    state = store.create(config_fingerprint="fixture", model_base_url="http://fixture")
    tail = record(store, state, "ORIGINAL")
    path = store.history_path(state.session_id)
    if damage == "truncated_source":
        path.write_bytes(path.read_bytes().splitlines(keepends=True)[0])
    else:
        with store._sqlite_connect() as db:
            if damage == "missing_index_tail":
                db.execute("DELETE FROM events WHERE session_id=? AND sequence=?", (state.session_id, tail.sequence))
            else:
                db.execute("UPDATE indexed_sessions SET complete_through=? WHERE session_id=?", (tail.sequence + 1, state.session_id))
    before = path.read_bytes()
    with pytest.raises(HistoryCorruptionError):
        record(store, state, "MUST_NOT_APPEND")
    assert path.read_bytes() == before


def test_source_change_after_verified_snapshot_is_detected_before_append(tmp_path, monkeypatch):
    store = HistoryStore(tmp_path / "history")
    state = store.create(config_fingerprint="fixture", model_base_url="http://fixture")
    peer = HistoryStore(store.root, write_projections=False)
    fresh = peer.rebuild_from_history(state.session_id)
    original_ensure = store._ensure_session_indexed
    committed = []

    def interleaved_writer(session_id):
        snapshot = original_ensure(session_id)
        committed.append(record(peer, fresh, "OTHER_WRITER"))
        return snapshot

    with monkeypatch.context() as patch:
        patch.setattr(store, "_ensure_session_indexed", interleaved_writer)
        with pytest.raises(HistoryInvariantError, match="changed after writer verification"):
            record(store, state, "STALE_WRITER")
    rows = store.read_history(state.session_id)
    assert len(rows) == 2 and rows[-1] == committed[0]


def test_normal_warm_writes_do_not_rescan_history(tmp_path, monkeypatch):
    store = HistoryStore(tmp_path / "history")
    state = store.create(config_fingerprint="fixture", model_base_url="http://fixture")
    def unexpected_scan(*args, **kwargs):
        pytest.fail("warm local append must not rescan canonical history")
    with monkeypatch.context() as patch:
        patch.setattr(store, "_iter_history_jsonl", unexpected_scan)
        first = record(store, state, "FIRST")
        second = record(store, state, "SECOND")
    assert second.prev_hash == first.hash
    assert store.read_history(state.session_id)[-2:] == [first, second]


@pytest.mark.parametrize("operation", ["page", "range", "search"])
def test_cold_identity_scan_accepts_cooperating_append_after_optimistic_stamp(tmp_path, monkeypatch, operation):
    store = HistoryStore(tmp_path / "history")
    state = store.create(config_fingerprint="fixture", model_base_url="http://fixture")
    first = record(store, state, "FIRST")
    reader = HistoryStore(store.root, write_projections=False)
    initial_source = reader._history_source
    added = []

    def race(session_id):
        observed = initial_source(session_id)
        if not added:
            added.append(record(store, state, "CONCURRENT_APPEND"))
        return observed

    with monkeypatch.context() as patch:
        patch.setattr(reader, "_history_source", race)
        if operation == "page":
            rows, following = reader.read_history_event_page(
                state.session_id, start_sequence=1, limit=20, event_types=("error",))
            assert rows == [first, added[0]] and following == added[0].sequence + 1
        elif operation == "range":
            assert list(reader.iter_history(state.session_id, start_sequence=first.sequence)) == [first, added[0]]
        else:
            reader._verify_history_search_candidates(state.session_id, [first])
    assert reader.read_history(state.session_id)[-1] == added[0]


def test_cold_identity_scan_recovers_interrupted_append_after_optimistic_stamp(tmp_path, monkeypatch):
    from swaag import history as history_module

    store = HistoryStore(tmp_path / "history")
    state = store.create(config_fingerprint="fixture", model_base_url="http://fixture")
    reader = HistoryStore(store.root, write_projections=False)
    initial_source = reader._history_source
    original_append = history_module.append_text
    interrupted = []

    def append_then_interrupt(*args, **kwargs):
        original_append(*args, **kwargs)
        raise RuntimeError("fixture interrupted before index commit")

    def race(session_id):
        observed = initial_source(session_id)
        if not interrupted:
            with monkeypatch.context() as patch:
                patch.setattr(history_module, "append_text", append_then_interrupt)
                with pytest.raises(RuntimeError, match="fixture interrupted"):
                    record(store, state, "RECOVER_EXACT_TAIL")
            interrupted.append(True)
            # Simulate eviction of the old coherent identity snapshot.
            # Otherwise a reader may correctly return that earlier page.
            reader._verified_jsonl_stats.source_index_put(session_id, None, None)
        return observed

    with monkeypatch.context() as patch:
        patch.setattr(reader, "_history_source", race)
        rows, following = reader.read_history_event_page(
            state.session_id, start_sequence=1, limit=20, event_types=("error",))
    assert len(rows) == 1 and rows[0].payload["error"] == "RECOVER_EXACT_TAIL"
    assert reader._sqlite_complete_through(state.session_id) == rows[0].sequence
    assert following == rows[0].sequence + 1
