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


def message_event(store, state, value):
    from swaag.types import Message
    from dataclasses import asdict
    return store.record_event(state, "message_added",
        {"message": asdict(Message(role="user", content=value, created_at="fixture"))})


@pytest.mark.parametrize("damage", ["altered", "omitted", "retyped"])
@pytest.mark.parametrize("reader", ["forward", "reverse", "messages", "replay"])
def test_direct_history_readers_refuse_substituted_or_missing_sources(tmp_path, damage, reader):
    store, state = create_store(tmp_path)
    sid = state.session_id
    source = message_event(store, state, "ORIGINAL_DIRECT_FIXTURE")
    canonical = store.history_path(sid).read_bytes()
    with store._sqlite_connect() as db:
        if damage == "altered":
            db.execute("UPDATE events SET payload_json=json_set(payload_json,'$.message.content','FORGED') WHERE session_id=? AND sequence=?",
                       (sid, source.sequence))
        elif damage == "omitted":
            db.execute("DELETE FROM events WHERE session_id=? AND sequence=?", (sid, source.sequence))
        else:
            db.execute("UPDATE events SET event_type='error' WHERE session_id=? AND sequence=?",
                       (sid, source.sequence))
        db.commit()
    reopened = HistoryStore(store.root, write_projections=False)
    with pytest.raises(HistoryCorruptionError):
        if reader == "forward":
            reopened.read_history(sid)
        elif reader == "reverse":
            list(reopened.iter_history_reverse(sid, event_types=("message_added",)))
        elif reader == "messages":
            reopened.read_authoritative_messages(sid)
        else:
            reopened.rebuild_from_history(sid, prefer_checkpoint=False)
    assert store.history_path(sid).read_bytes() == canonical


@pytest.mark.parametrize("damage", ["remove_link", "add_link", "delete_latest"])
def test_exact_receipt_membership_cannot_be_forged_in_index(tmp_path, damage):
    store, state = create_store(tmp_path)
    sid = state.session_id
    def failure(ids):
        return store.record_event(state, "model_call_failed", {
            "call_id":"f", "kind":"orchestrator_interaction", "prompt_mode":"lean",
            "attempt":1, "error":"failed", "error_type":"Fixture",
            "terminal_control_ids":ids})
    old = failure(["receipt"])
    latest = failure(["receipt", "other"])
    unrelated = failure(["receipt-extra"])
    def query():
        return store.iter_history_reverse(sid, event_types=("model_call_failed",),
                                          receipt_control_id="receipt")
    assert [row.sequence for row in query()] == [latest.sequence, old.sequence]
    with store._sqlite_connect() as db:
        if damage == "delete_latest":
            db.execute("DELETE FROM events WHERE session_id=? AND sequence=?", (sid, latest.sequence))
        else:
            target = latest if damage == "remove_link" else unrelated
            ids = '["elsewhere"]' if damage == "remove_link" else '["receipt"]'
            db.execute("UPDATE events SET payload_json=json_set(payload_json,'$.terminal_control_ids',json(?)) WHERE session_id=? AND sequence=?",
                       (ids, sid, target.sequence))
        db.commit()
    # Many real callers request only the most recent matching event. Missing
    # or forged newer membership must fail before an older row can be served.
    with pytest.raises(HistoryCorruptionError):
        next(query())


def test_warm_reverse_filters_receipt_without_decoding_unrelated_body(tmp_path, monkeypatch):
    store, state = create_store(tmp_path)
    sid = state.session_id
    base = {"call_id":"f", "kind":"orchestrator_interaction", "prompt_mode":"lean",
            "attempt":1, "error_type":"Fixture"}
    wanted = store.record_event(state, "model_call_failed",
        {**base, "error":"small", "terminal_control_ids":["receipt"]})
    store.record_event(state, "model_call_failed",
        {**base, "error":"UNRELATED_LARGE_BODY" + "x" * 1048576,
         "terminal_control_ids":["unrelated"]})
    real_loads = json.loads
    def guard(data, *args, **kwargs):
        assert "UNRELATED_LARGE_BODY" not in data
        return real_loads(data, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(json, "loads", guard)
        patch.setattr(store, "_iter_history_jsonl", lambda *a, **k: pytest.fail("warm source rescan"))
        assert list(store.iter_history_reverse(sid, event_types=("model_call_failed",),
                                               receipt_control_id="receipt")) == [wanted]


def test_oversized_cold_range_spills_compact_refs_once_and_keeps_order(tmp_path, monkeypatch):
    from swaag import history as history_module
    from unittest.mock import patch
    monkeypatch.setattr(history_module, "_SOURCE_IDENTITY_CACHE_LIMIT", 2)
    store, state = create_store(tmp_path)
    sid = state.session_id
    rows = [event(store, state, f"fixture-{i}") for i in range(8)]
    with patch.object(store, "_iter_history_jsonl", wraps=store._iter_history_jsonl) as scan:
        assert list(store.iter_history(sid, start_sequence=rows[1].sequence,
                                       end_sequence=rows[5].sequence)) == rows[1:6]
        assert list(store.iter_history_reverse(sid, event_types=("error",),
                                               end_sequence=rows[5].sequence)) == list(reversed(rows[:6]))
        assert scan.call_count == 2, "one source verification per oversized range, not per event"
    assert sum(index.weight for index in store._verified_jsonl_stats.source_indexes.values()) <= 2


def test_untrusted_checkpoint_never_replaces_original_messages(tmp_path):
    store, state = create_store(tmp_path)
    sid = state.session_id
    message_event(store, state, "ORIGINAL_CHECKPOINT_FIXTURE")
    path = store.checkpoint_path(sid)
    assert store.rebuild_from_history(sid).messages[-1].content == "ORIGINAL_CHECKPOINT_FIXTURE"
    original = path.read_bytes()
    path.write_bytes(original.replace(b"ORIGINAL_CHECKPOINT_FIXTURE", b"FORGED_CHECKPOINT_FIXTURE"))
    assert path.read_bytes() != original
    assert HistoryStore(store.root).rebuild_from_history(sid).messages[-1].content == "ORIGINAL_CHECKPOINT_FIXTURE"
    # Simulate a fresh process without in-memory checkpoint trust.
    store._verified_jsonl_stats.checkpoint_digests.clear()
    assert HistoryStore(store.root).rebuild_from_history(sid).messages[-1].content == "ORIGINAL_CHECKPOINT_FIXTURE"
    assert path.read_bytes() != original  # observation is not silent repair


def test_trusted_checkpoint_preserves_warm_rebuild_and_exact_append(tmp_path, monkeypatch):
    store, state = create_store(tmp_path)
    sid = state.session_id
    message_event(store, state, "first")
    state = store.rebuild_from_history(sid)
    assert store._verified_jsonl_stats.checkpoint_get(sid) is not None
    with monkeypatch.context() as patch:
        patch.setattr(store, "_apply_event", lambda *a: pytest.fail("warm replayed old events"))
        assert store.rebuild_from_history(sid).messages[-1].content == "first"
    message_event(store, state, "second")
    with monkeypatch.context() as patch:
        patch.setattr(store, "_apply_event", lambda *a: pytest.fail("warm replayed old events"))
        assert store.rebuild_from_history(sid).messages[-1].content == "second"


def test_mutated_in_memory_state_cannot_certify_checkpoint(tmp_path):
    store, state = create_store(tmp_path)
    sid = state.session_id
    message_event(store, state, "ORIGINAL")
    state = store.rebuild_from_history(sid)
    state.messages[-1].content = "FORGED"
    event(store, state, "legitimate new event")
    assert store.rebuild_from_history(sid).messages[-1].content == "ORIGINAL"


@pytest.mark.parametrize("direction", ["forward", "reverse"])
def test_direct_archive_reader_rejects_missing_or_forged_tail(tmp_path, direction):
    store, state = create_store(tmp_path)
    sid = state.session_id
    tail = event(store, state, "ARCHIVE_ORIGINAL")
    archived = store.archive_session(sid, remove_active=True)
    shard = Path(archived["shard_path"])
    shard.chmod(0o600)
    def query():
        return list(store.iter_history(sid) if direction == "forward" else
                    store.iter_history_reverse(sid, event_types=("error",)))
    assert query()[-1] == tail
    with sqlite3.connect(shard) as db:
        db.execute("UPDATE events SET payload_json=json_set(payload_json,'$.error','FORGED') WHERE sequence=?",
                   (tail.sequence,))
        db.commit()
    with pytest.raises(HistoryCorruptionError):
        query()


def test_direct_range_freezes_canonical_tail_across_racing_append(tmp_path, monkeypatch):
    store, state = create_store(tmp_path)
    sid = state.session_id
    first = event(store, state, "FIRST")
    original_iter = store._iter_history_sqlite
    added = []
    def racing(*args, **kwargs):
        assert kwargs["end_sequence"] == first.sequence
        added.append(event(store, state, "LATER"))
        yield from original_iter(*args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(store, "_iter_history_sqlite", racing)
        assert list(store.iter_history_reverse(sid, event_types=("error",))) == [first]
    assert list(store.iter_history_reverse(sid, event_types=("error",))) == [added[0], first]
