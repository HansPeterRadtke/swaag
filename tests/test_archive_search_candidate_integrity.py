"""Archived lexical candidates must match their exact source event."""
from contextlib import closing
from pathlib import Path
import json
import sqlite3

import pytest

from swaag.history import HistoryStore, HistoryCorruptionError
from swaag.history_archive import HistoryArchiveStore, ArchiveStorageError


def archived(tmp_path):
    store = HistoryStore(tmp_path / "history")
    state = store.create(session_id="archive_fixture", config_fingerprint="fixture",
                         model_base_url="http://fixture")
    event = store.record_event(state, "error", {
        "operation": "fixture", "error_type": "Fixture", "error": "OWN_ARCHIVE_MARKER",
    })
    entry = store.archive_session(state.session_id, remove_active=True)
    return store, state.session_id, event, Path(entry["shard_path"])


@pytest.mark.parametrize("interface", ["archive", "history"])
@pytest.mark.parametrize("damage", ["foreign_text", "event_type", "duplicate", "text_sequence"])
def test_mismatched_archive_candidate_is_refused(tmp_path, interface, damage):
    store, sid, event, shard = archived(tmp_path)
    shard.chmod(0o600)
    query = "OWN_ARCHIVE_MARKER"
    with closing(sqlite3.connect(shard)) as db, db:
        if damage == "foreign_text":
            query = "FOREIGN_ARCHIVE_MARKER"
            content = json.dumps({"type": event.event_type, "payload": {
                "operation": "fixture", "error_type": "Fixture", "error": query,
            }}, sort_keys=True)
            db.execute("UPDATE events_fts SET content=? WHERE sequence=?", (content, event.sequence))
        elif damage == "event_type":
            db.execute("UPDATE events_fts SET event_type='assistant_progress' WHERE sequence=?", (event.sequence,))
        elif damage == "duplicate":
            db.execute("INSERT INTO events_fts(sequence,event_type,content) "
                       "SELECT sequence,event_type,content FROM events_fts WHERE sequence=?", (event.sequence,))
        else:
            db.execute("UPDATE events_fts SET sequence=CAST(sequence AS TEXT) WHERE sequence=?", (event.sequence,))
    before = shard.read_bytes()
    if interface == "archive":
        with pytest.raises(ArchiveStorageError):
            HistoryArchiveStore(store.root).search(sid, query)
    else:
        with pytest.raises(HistoryCorruptionError):
            store.query_history_details(sid, query)
    assert shard.read_bytes() == before


def test_direct_archive_search_refuses_orphan(tmp_path):
    store, sid, event, shard = archived(tmp_path)
    shard.chmod(0o600)
    with closing(sqlite3.connect(shard)) as db, db:
        db.execute("UPDATE events_fts SET sequence=9999 WHERE sequence=?", (event.sequence,))
    before = shard.read_bytes()
    with pytest.raises(ArchiveStorageError):
        HistoryArchiveStore(store.root).search(sid, "OWN_ARCHIVE_MARKER")
    assert shard.read_bytes() == before


def test_direct_archive_search_refuses_changed_event_and_matching_index(tmp_path):
    store, sid, event, shard = archived(tmp_path)
    shard.chmod(0o600)
    payload = dict(event.payload, error="FORGED_ARCHIVE_MARKER")
    content = json.dumps({"type": event.event_type, "payload": payload}, sort_keys=True)
    with closing(sqlite3.connect(shard)) as db, db:
        db.execute("UPDATE events SET payload_json=? WHERE sequence=?",
                   (json.dumps(payload, sort_keys=True, separators=(",", ":")), event.sequence))
        db.execute("UPDATE events_fts SET content=? WHERE sequence=?", (content, event.sequence))
    before = shard.read_bytes()
    with pytest.raises(ArchiveStorageError):
        HistoryArchiveStore(store.root).search(sid, "FORGED_ARCHIVE_MARKER")
    assert shard.read_bytes() == before


def test_clean_archive_candidate_is_exact(tmp_path):
    store, sid, event, shard = archived(tmp_path)
    before = shard.read_bytes()
    hits = HistoryArchiveStore(store.root).search(sid, "OWN_ARCHIVE_MARKER")
    assert hits == [{"sequence": event.sequence, "event_type": event.event_type,
                     "content": json.dumps({"type": event.event_type, "payload": event.payload}, sort_keys=True)}]
    matches = store.query_history_details(sid, "OWN_ARCHIVE_MARKER")["matches"]
    assert len(matches) == 1
    assert matches[0]["hash"] == event.hash and matches[0]["payload"] == event.payload
    assert shard.read_bytes() == before
