"""Private, network-free tests of original-history retrieval authority."""
import hashlib
import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from swaag.history import HistoryStore, HistoryCorruptionError, HistoryInvariantError


def create_store(tmp_path):
    store = HistoryStore(tmp_path / "history")
    state = store.create(config_fingerprint="fixture", model_base_url="http://fixture")
    return store, state


def event(store, state, value):
    return store.record_event(state, "error", {
        "operation": "fixture", "error_type": "Test", "error": value,
    })


@pytest.mark.parametrize("damage", ["altered", "omitted"])
def test_filtered_history_page_preserves_exact_source(tmp_path, damage):
    store, state = create_store(tmp_path)
    source = event(store, state, "ORIGINAL_SMALL_PAYLOAD")
    original = store.history_path(state.session_id).read_bytes()
    with store._sqlite_connect() as db:
        if damage == "altered":
            db.execute("UPDATE events SET payload_json=json_set(payload_json,'$.error','FORGED_SMALL_PAYLOAD') "
                       "WHERE session_id=? AND sequence=?", (state.session_id, source.sequence))
        else:
            db.execute("DELETE FROM events WHERE session_id=? AND sequence=?",
                       (state.session_id, source.sequence))
        db.commit()
    reopened = HistoryStore(store.root)
    try:
        rows, next_sequence = reopened.read_history_event_page(
            state.session_id, start_sequence=1, limit=16, event_types=("error",))
    except HistoryCorruptionError:
        pass
    else:
        assert rows == [source] and next_sequence == source.sequence + 1
    assert store.history_path(state.session_id).read_bytes() == original


def test_archived_window_cannot_return_forged_source(tmp_path):
    store, state = create_store(tmp_path)
    source = event(store, state, "ORIGINAL_ARCHIVED_PAYLOAD")
    archive = store.archive_session(state.session_id, remove_active=True)
    shard = Path(archive["shard_path"])
    shard.chmod(0o600)
    with sqlite3.connect(shard) as db:
        db.execute("UPDATE events SET payload_json=json_set(payload_json,'$.error','FORGED_ARCHIVED_PAYLOAD') "
                   "WHERE sequence=?", (source.sequence,))
        db.commit()
    try:
        rows = HistoryStore(store.root).read_history_window(
            state.session_id, start_sequence=source.sequence, limit=1)
    except HistoryCorruptionError:
        pass
    else:
        assert rows == [source]


def test_warm_filtered_read_and_exact_large_payload_retrieval(tmp_path, monkeypatch):
    store, state = create_store(tmp_path)
    body = "LARGE_ORIGINAL_MARKER:" + "0123456789abcdef" * 65536
    large = event(store, state, body)
    selected = store.record_event(state, "turn_started",
        {"turn_index": 1, "user_text": "Bounded snapshot"})
    store._ensure_session_indexed(state.session_id)
    original_loads = json.loads
    def reject_large_decode(text, *args, **kwargs):
        assert "LARGE_ORIGINAL_MARKER" not in text
        return original_loads(text, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(json, "loads", reject_large_decode)
        rows, cursor = store.read_history_event_page(state.session_id,
            start_sequence=1, limit=16, event_types=("turn_started",))
        assert rows == [selected] and cursor == selected.sequence + 1
    result = store.read_history_window(state.session_id, start_sequence=large.sequence, limit=1)
    assert result == [large]
    assert hashlib.sha256(result[0].payload["error"].encode()).hexdigest() == hashlib.sha256(body.encode()).hexdigest()


def test_independent_concurrent_stale_writers_preserve_chain(tmp_path):
    store, state = create_store(tmp_path)
    sid = state.session_id
    gate = threading.Barrier(2)
    def write(value):
        peer = HistoryStore(store.root, write_projections=False)
        snapshot = peer.rebuild_from_history(sid)
        gate.wait(timeout=10)
        try:
            return ("committed", event(peer, snapshot, value))
        except HistoryInvariantError:
            return ("stale", None)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(write, x) for x in ("writer-one", "writer-two")]
        results = [f.result(timeout=30) for f in futures]
    assert sorted(x[0] for x in results) == ["committed", "stale"]
    rows = HistoryStore(store.root).read_history(sid)
    assert len(rows) == 2 and rows[-1] == next(x[1] for x in results if x[0] == "committed")
    assert rows[-1].prev_hash == rows[0].hash
    assert rows[-1].sequence == 2


def test_interrupted_index_commit_recovers_exact_durable_append(tmp_path, monkeypatch):
    from swaag import history as history_module

    store, state = create_store(tmp_path)
    sid = state.session_id
    original_append = history_module.append_text
    class InterruptedCommit(RuntimeError):
        pass
    def append_then_interrupt(*args, **kwargs):
        original_append(*args, **kwargs)
        raise InterruptedCommit("injected crash after canonical append, before SQL commit")
    with monkeypatch.context() as patch:
        patch.setattr(history_module, "append_text", append_then_interrupt)
        with pytest.raises(InterruptedCommit):
            event(store, state, "EXACT_INTERRUPTED_APPEND")
    canonical = store.history_path(sid).read_bytes()
    assert state.event_count == 1
    assert b"EXACT_INTERRUPTED_APPEND" in canonical
    assert store._sqlite_complete_through(sid) == 1
    reader = HistoryStore(store.root, write_projections=False)
    recovered = reader.read_history(sid)
    assert len(recovered) == 2 and recovered[-1].payload["error"] == "EXACT_INTERRUPTED_APPEND"
    assert recovered[-1].prev_hash == recovered[0].hash
    assert reader._sqlite_complete_through(sid) == 2
    assert store.history_path(sid).read_bytes() == canonical
    rebuilt = reader.rebuild_from_history(sid)
    after = event(reader, rebuilt, "NEXT_NEW_APPEND")
    final = reader.read_history(sid)
    assert len(final) == 3 and final[-1] == after
    assert after.prev_hash == recovered[-1].hash


def test_independent_writer_racing_snapshot_is_seen_on_following_page(tmp_path, monkeypatch):
    store, state = create_store(tmp_path)
    sid = state.session_id
    first = event(store, state, "FIRST")
    reader = HistoryStore(store.root, write_projections=False)
    reader._ensure_session_indexed(sid)
    entered = threading.Event()
    appended = threading.Event()
    original_iter = reader._iter_history_sqlite
    added = []
    def coordinated_read(*args, **kwargs):
        assert kwargs["end_sequence"] == first.sequence
        entered.set()
        assert appended.wait(timeout=10)
        yield from original_iter(*args, **kwargs)
    def write():
        assert entered.wait(timeout=10)
        try:
            added.append(event(store, state, "SECOND"))
        finally:
            appended.set()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(write)
        with monkeypatch.context() as patch:
            patch.setattr(reader, "_iter_history_sqlite", coordinated_read)
            page, cursor = reader.read_history_event_page(sid, start_sequence=1,
                limit=16, event_types=("error",))
        future.result(timeout=20)
    assert page == [first] and cursor == first.sequence + 1
    following, cursor2 = reader.read_history_event_page(sid, start_sequence=cursor,
        limit=16, event_types=("error",))
    assert following == added and cursor2 == added[0].sequence + 1


def test_exact_active_window_rejects_forged_payload(tmp_path):
    store, state = create_store(tmp_path)
    source = event(store, state, "EXACT_ORIGINAL")
    with store._sqlite_connect() as db:
        db.execute("UPDATE events SET payload_json=json_set(payload_json,'$.error','FORGED') "
                   "WHERE session_id=? AND sequence=?", (state.session_id, source.sequence))
        db.commit()
    with pytest.raises(HistoryCorruptionError):
        store.read_history_window(state.session_id, start_sequence=source.sequence, limit=1)


def test_large_identity_cache_limit_preserves_exact_pages(tmp_path, monkeypatch):
    from swaag import history as history_module
    monkeypatch.setattr(history_module, "_SOURCE_IDENTITY_CACHE_LIMIT", 2)
    store, state = create_store(tmp_path)
    rows = [event(store, state, str(i)) for i in range(5)]
    assert store.read_history_window(state.session_id, start_sequence=3, limit=2) == rows[1:3]
    assert sum(len(index.refs) for index in store._verified_jsonl_stats.source_indexes.values()) <= 2


def test_archived_filtered_page_rejects_missing_tail(tmp_path):
    store, state = create_store(tmp_path)
    source = event(store, state, "ARCHIVED_TAIL")
    archive = store.archive_session(state.session_id, remove_active=True)
    shard = Path(archive["shard_path"])
    shard.chmod(0o600)
    with sqlite3.connect(shard) as db:
        db.execute("DELETE FROM events WHERE sequence=?", (source.sequence,))
        db.commit()
    with pytest.raises(HistoryCorruptionError, match="incomplete"):
        HistoryStore(store.root).read_history_event_page(
            state.session_id, start_sequence=1, limit=16, event_types=("error",))
