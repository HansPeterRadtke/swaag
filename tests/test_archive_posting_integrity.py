"""Actual native FTS posting integrity on closed, disposable archive shards."""
from contextlib import closing
from pathlib import Path
import sqlite3

import pytest

from swaag.history import HistoryStore, HistoryCorruptionError
from swaag.history_archive import ArchiveStorageError, HistoryArchiveStore


def fixture_history(tmp_path):
    store = HistoryStore(tmp_path / "history")
    state = store.create(session_id="posting_fixture", config_fingerprint="fixture",
                         model_base_url="http://fixture")
    event = store.record_event(state, "error", {
        "operation": "fixture", "error_type": "Fixture",
        "error": "originallexicaltoken ÄÖÜ searchable",
    })
    return store, state.session_id, event


def snapshot(path):
    s = path.stat()
    return (path.read_bytes(), s.st_mode, s.st_ino, s.st_dev,
            s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def stale_postings(shard, sequence):
    """Replace the postings, then restore exactly the logical shadow row."""
    shard.chmod(0o600)
    with closing(sqlite3.connect(shard)) as db, db:
        before = db.execute("SELECT sequence,event_type,content FROM events_fts "
                            "ORDER BY sequence,rowid").fetchall()
        canonical = db.execute("SELECT * FROM events ORDER BY sequence").fetchall()
        rowid, content = db.execute("SELECT rowid,content FROM events_fts WHERE sequence=?",
                                    (sequence,)).fetchone()
        db.execute("UPDATE events_fts SET content='stalelexicaltoken' WHERE rowid=?", (rowid,))
        # Only the content shadow row, not its postings, is restored.
        db.execute("UPDATE events_fts_content SET c2=? WHERE id=?", (content,rowid))
        assert db.execute("SELECT sequence,event_type,content FROM events_fts "
                          "ORDER BY sequence,rowid").fetchall() == before
        assert db.execute("SELECT * FROM events ORDER BY sequence").fetchall() == canonical
    shard.chmod(0o444)
    with closing(sqlite3.connect(shard.as_uri()+"?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA trusted_schema=OFF")
        assert db.execute("SELECT sequence FROM events_fts WHERE events_fts MATCH "
                          "'originallexicaltoken'").fetchall() == []
        assert db.execute("SELECT sequence FROM events_fts WHERE events_fts MATCH "
                          "'stalelexicaltoken'").fetchall() == [(sequence,)]
        assert db.execute("PRAGMA integrity_check(1)").fetchall() != [("ok",)]


def test_explicit_coverage_rejects_stale_internal_postings(tmp_path):
    store, sid, event = fixture_history(tmp_path)
    entry = store.archive_session(sid, remove_active=True)
    shard = Path(entry["shard_path"])
    stale_postings(shard, event.sequence)
    before = snapshot(shard)
    assert store.read_history(sid)[-1] == event
    with pytest.raises(ArchiveStorageError):
        HistoryArchiveStore(store.root).verify_lexical_coverage(sid)
    assert snapshot(shard) == before


def test_posting_damage_after_archive_writer_preserves_active_original(tmp_path, monkeypatch):
    store, sid, event = fixture_history(tmp_path)
    journal = store.history_path(sid)
    before = journal.read_bytes()
    source = store.read_history(sid)
    actual_write = HistoryArchiveStore.archive_events
    damaged = []

    def damaged_write(self, *args, **kwargs):
        entry = actual_write(self, *args, **kwargs)
        shard = Path(entry.shard_path)
        stale_postings(shard, event.sequence)
        damaged.append((shard, snapshot(shard)))
        return entry

    monkeypatch.setattr(HistoryArchiveStore, "archive_events", damaged_write)
    with pytest.raises(HistoryCorruptionError):
        store.archive_session(sid, remove_active=True)
    assert journal.read_bytes() == before
    assert store.read_history(sid) == source
    assert len(damaged) == 1 and snapshot(damaged[0][0]) == damaged[0][1]
    with store._sqlite_connect() as db:
        assert db.execute("SELECT COUNT(*) FROM events WHERE session_id=?", (sid,)).fetchone()[0] == len(source)
        assert db.execute("SELECT COUNT(*) FROM events_fts WHERE session_id=?", (sid,)).fetchone()[0] == len(source)


def test_already_archived_idempotent_readback_does_not_accept_posting_damage(tmp_path):
    store, sid, event = fixture_history(tmp_path)
    entry = store.archive_session(sid, remove_active=True)
    shard = Path(entry["shard_path"])
    stale_postings(shard, event.sequence)
    before = snapshot(shard)
    assert not store.history_path(sid).exists()
    with pytest.raises(HistoryCorruptionError):
        store.archive_session(sid, remove_active=True)
    assert not store.history_path(sid).exists()
    assert snapshot(shard) == before


def test_exact_rows_in_ordinary_table_are_not_fts_coverage(tmp_path):
    store, sid, event = fixture_history(tmp_path)
    entry = store.archive_session(sid, remove_active=True)
    shard = Path(entry["shard_path"])
    shard.chmod(0o600)
    with closing(sqlite3.connect(shard)) as db, db:
        rows = db.execute("SELECT sequence,event_type,content FROM events_fts "
                          "ORDER BY sequence,rowid").fetchall()
        db.execute("DROP TABLE events_fts")
        db.execute("CREATE TABLE events_fts(sequence INTEGER,event_type TEXT,content TEXT)")
        db.executemany("INSERT INTO events_fts VALUES(?,?,?)", rows)
        assert db.execute("PRAGMA integrity_check(1)").fetchall() == [("ok",)]
    shard.chmod(0o444)
    before = snapshot(shard)
    with pytest.raises(ArchiveStorageError):
        HistoryArchiveStore(store.root).verify_lexical_coverage(sid)
    assert snapshot(shard) == before


def test_clean_archive_verification_and_reentry_are_read_only(tmp_path):
    store, sid, event = fixture_history(tmp_path)
    entry = store.archive_session(sid, remove_active=True)
    shard = Path(entry["shard_path"])
    before = snapshot(shard)
    assert HistoryArchiveStore(store.root).verify_lexical_coverage(sid) == entry["event_count"]
    assert store.archive_session(sid, remove_active=True) == entry
    assert HistoryArchiveStore(store.root).search(sid, "originallexicaltoken")[0]["sequence"] == event.sequence
    assert snapshot(shard) == before
    assert not Path(str(shard)+"-wal").exists()
    assert not Path(str(shard)+"-shm").exists()
    assert not Path(str(shard)+"-journal").exists()
