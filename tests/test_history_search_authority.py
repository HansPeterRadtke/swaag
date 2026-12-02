"""Diagnostic: search results must never present changed index text as original."""
import sqlite3
from pathlib import Path
import pytest
from swaag.history import HistoryStore, HistoryCorruptionError
from swaag.utils import utc_now_iso

def fixture(store, sid, content):
    state = store.create(config_fingerprint="fixture", model_base_url="http://fixture", session_id=sid)
    row = store.record_event(state, "message_added", {"message": {
        "role": "user", "content": content, "created_at": utc_now_iso(),
        "name": None, "metadata": {}}})
    return state, row

@pytest.mark.parametrize("archived", [False, True])
def test_search_rejects_forged_payload_even_if_fts_lookup_is_valid(tmp_path, archived):
    store = HistoryStore(tmp_path/"history")
    state, row = fixture(store, "fixture_search", "SEARCH_AUTHORITY_MARKER original wording")
    if archived:
        a = store.archive_session(state.session_id, remove_active=True)
        path = Path(a["shard_path"]); path.chmod(0o600)
        db = sqlite3.connect(path)
        original = None
    else:
        db = store._sqlite_connect()
        original = store.history_path(state.session_id).read_bytes()
    with db as connection:
        connection.execute("UPDATE events SET payload_json=json_set(payload_json,'$.message.content','SEARCH_AUTHORITY_MARKER forged wording') WHERE session_id=? AND sequence=?", (state.session_id, row.sequence))
        connection.commit()
    if archived:
        db.close()
    try:
        details = HistoryStore(store.root).query_history_details(state.session_id, "SEARCH_AUTHORITY_MARKER")
    except HistoryCorruptionError:
        pass
    else:
        assert details["match_count"] >= 1
        assert all("forged wording" not in repr(x) for x in details["matches"])
        assert any("original wording" in repr(x) for x in details["matches"])
    if original is not None:
        assert store.history_path(state.session_id).read_bytes() == original

def test_mixed_session_source_is_rejected_before_index_mutation(tmp_path):
    foreign = HistoryStore(tmp_path/"foreign")
    state, row = fixture(foreign, "foreign_fixture", "UNRELATED_CANONICAL_SOURCE")
    store = HistoryStore(tmp_path/"target")
    expected = "expected_fixture"
    path = store.history_path(expected)
    path.parent.mkdir(parents=True)
    path.write_bytes(foreign.history_path(state.session_id).read_bytes())
    original = path.read_bytes()
    with pytest.raises(HistoryCorruptionError):
        store.read_history(expected)
    with store._sqlite_connect() as db:
        rows = db.execute("SELECT COUNT(*) FROM events WHERE session_id=?", (state.session_id,)).fetchone()
        assert rows[0] == 0
    assert path.read_bytes() == original


def test_warm_search_does_not_decode_unselected_large_payload(tmp_path, monkeypatch):
    import json
    store = HistoryStore(tmp_path/"history")
    state, row = fixture(store, "fixture_search", "SPECIFIC_SEARCH_TERM exact wording")
    store.record_event(state, "error", {
        "operation": "fixture", "error_type": "Test",
        "error": "UNRELATED_LARGE_PAYLOAD" + "z" * 1048576,
    })
    store._ensure_session_indexed(state.session_id)
    original_loads = json.loads
    def guard(text, *args, **kwargs):
        assert "UNRELATED_LARGE_PAYLOAD" not in text
        return original_loads(text, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(json, "loads", guard)
        result = store.query_history_details(state.session_id, "SPECIFIC_SEARCH_TERM")
    assert result["match_count"] == 1
    assert result["matches"][0]["sequence"] == row.sequence
    assert result["matches"][0]["hash"] == row.hash
