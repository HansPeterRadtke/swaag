"""Archived cutoff ranking and exact lexical coverage before source retirement."""
from contextlib import closing
from pathlib import Path
import sqlite3

import pytest

from swaag.history import HistoryStore, HistoryCorruptionError
from swaag.history_archive import ArchiveStorageError, HistoryArchiveStore


def make_history(tmp_path):
    store = HistoryStore(tmp_path / "history")
    state = store.create(session_id="coverage_fixture", config_fingerprint="fixture",
                         model_base_url="http://fixture")
    def add(text):
        return store.record_event(state, "error", {
            "operation": "fixture", "error_type": "Fixture", "error": text,
        })
    # The long eligible record ranks below every newer short record.
    early = add("cutoffmarker " + "padding " * 120)
    late = [add("cutoffmarker") for _ in range(25)]
    return store, state, early, late


def test_archived_cutoff_applied_before_candidate_budget(tmp_path):
    store, state, early, late = make_history(tmp_path)
    entry = store.archive_session(state.session_id, remove_active=True)
    shard = Path(entry["shard_path"])
    before = shard.read_bytes()
    unrestricted = store.query_history_details(state.session_id, "cutoffmarker", max_results=1)
    assert unrestricted["matches"][0]["sequence"] > early.sequence
    details = store.query_history_details(state.session_id, "cutoffmarker",
                                         max_results=1, end_sequence=early.sequence)
    assert details["match_count"] == 1
    assert details["matches"][0]["sequence"] == early.sequence
    assert details["matches"][0]["hash"] == early.hash
    assert details["ranking_candidate_count"] == 1
    assert details["ranking_candidate_limit_reached"] is False
    assert details["result_limit_reached"] is False
    assert shard.read_bytes() == before


def test_archive_exact_prefix_with_limit_and_no_eligible_hit(tmp_path):
    store, state, early, late = make_history(tmp_path)
    store.archive_session(state.session_id, remove_active=True)
    details = store.query_history_details(state.session_id, "cutoffmarker",
                                         max_results=1, end_sequence=late[0].sequence)
    assert details["match_count"] == 1
    assert details["matches"][0]["sequence"] in {early.sequence, late[0].sequence}
    assert details["ranking_candidate_count"] == 2
    assert details["ranking_candidate_limit_reached"] is False
    assert details["result_limit_reached"] is True
    empty = store.query_history_details(state.session_id, "cutoffmarker",
                                       max_results=1, end_sequence=early.sequence-1)
    assert empty["match_count"] == 0
    assert empty["ranking_candidate_count"] == 0
    assert empty["ranking_candidate_limit_reached"] is False
    assert empty["result_limit_reached"] is False


@pytest.mark.parametrize("damage", ["missing", "duplicate_other", "wrong_content", "wrong_type", "text_sequence"])
def test_failed_archive_lexical_readback_does_not_remove_active_source(tmp_path, monkeypatch, damage):
    store = HistoryStore(tmp_path/"history")
    state = store.create(session_id="retirement_fixture", config_fingerprint="fixture",
                         model_base_url="http://fixture")
    row = store.record_event(state, "error", {
        "operation": "fixture", "error_type": "Fixture", "error": "ERASE_NOT_AUTHORIZED",
    })
    path = store.history_path(state.session_id)
    before = path.read_bytes()
    original = HistoryArchiveStore.archive_events
    damaged = []
    def archive_then_damage(self, *args, **kwargs):
        entry = original(self, *args, **kwargs)
        shard = Path(entry.shard_path)
        shard.chmod(0o600)
        with closing(sqlite3.connect(shard)) as db, db:
            if damage == "missing":
                db.execute("DELETE FROM events_fts WHERE sequence=?", (row.sequence,))
            elif damage == "duplicate_other":
                db.execute("DELETE FROM events_fts WHERE sequence=?", (row.sequence,))
                db.execute("INSERT INTO events_fts(sequence,event_type,content) SELECT sequence,event_type,content FROM events_fts WHERE sequence=1")
            elif damage == "wrong_content":
                db.execute("UPDATE events_fts SET content='other fixture' WHERE sequence=?", (row.sequence,))
            elif damage == "wrong_type":
                db.execute("UPDATE events_fts SET event_type='assistant_progress' WHERE sequence=?", (row.sequence,))
            else:
                db.execute("UPDATE events_fts SET sequence=CAST(sequence AS TEXT) WHERE sequence=?", (row.sequence,))
        damaged.append((shard, shard.read_bytes()))
        return entry
    monkeypatch.setattr(HistoryArchiveStore, "archive_events", archive_then_damage)
    with pytest.raises((HistoryCorruptionError, ArchiveStorageError)):
        store.archive_session(state.session_id, remove_active=True)
    assert path.read_bytes() == before
    assert store.read_history(state.session_id)[-1].hash == row.hash
    assert damaged and damaged[0][0].read_bytes() == damaged[0][1]
    with store._sqlite_connect() as db:
        assert db.execute("SELECT COUNT(*) FROM events WHERE session_id=?", (state.session_id,)).fetchone()[0] == row.sequence
        assert db.execute("SELECT COUNT(*) FROM events_fts WHERE session_id=?", (state.session_id,)).fetchone()[0] == row.sequence


def test_clean_archive_retirement_preserves_exact_searchable_events(tmp_path):
    store = HistoryStore(tmp_path/"history")
    state = store.create(session_id="clean_fixture", config_fingerprint="fixture",
                         model_base_url="http://fixture")
    row = store.record_event(state, "error", {
        "operation": "fixture", "error_type": "Fixture", "error": "uniquelexicaltoken",
    })
    path = store.history_path(state.session_id)
    old_events = store.read_history(state.session_id)
    entry = store.archive_session(state.session_id, remove_active=True)
    assert not path.exists()
    assert store.read_history(state.session_id) == old_events
    details = store.query_history_details(state.session_id, "uniquelexicaltoken")
    assert [r["hash"] for r in details["matches"]] == [row.hash]
    with closing(sqlite3.connect(Path(entry["shard_path"]).as_uri()+"?mode=ro&immutable=1", uri=True)) as db:
        assert db.execute("SELECT COUNT(*) FROM events_fts").fetchone()[0] == len(old_events)
