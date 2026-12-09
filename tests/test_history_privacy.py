"""Isolated deletion-component and restore-admission tests, not live erasure."""
from contextlib import closing
import hashlib
import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import pytest

from swaag.communication import CommunicationService
from swaag.embedding_index import AsyncEmbeddingIndexer, DerivedEmbeddingIndex, _EMBEDDING_INDEX_MIGRATIONS
from swaag.history import HistoryStore
from swaag.history_privacy import (
    HistoryPrivacyFence, PrivacyRestoreError, capture_history_privacy_fence,
    require_history_privacy_fence,
)
from swaag.orchestrator_operations import (
    OrchestratorOperations, OperationPayloadRetired, _OPERATION_MIGRATIONS,
)
from swaag.sqlite_schema import apply_sqlite_migrations
from swaag.utils import utc_now_iso


SID = "session_fixture"
OTHER = "session_control"
MARKER = "SYNTHETIC_DELETE_ONLY_72158"
KEEP = "UNCHANGED_CONTROL_72159"


class Provider:
    def __init__(self):
        self.calls = []
    def embed(self, texts):
        self.calls.extend(texts)
        return [[1.0, 0.0] if MARKER in text else [0.0, 1.0] for text in texts]


class BlockingProvider(Provider):
    def __init__(self):
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()

    def embed(self, texts):
        if any(MARKER in text for text in texts):
            self.entered.set()
            assert self.release.wait(10)
        return super().embed(texts)


def read_rows(index):
    with index._connect() as db:
        return [tuple(row) for row in db.execute(
            "SELECT session_id,sequence,field,text_hash,vector_json FROM embeddings "
            "ORDER BY session_id,sequence,field")]


def complete(ledger, key, *, sid=SID, status="completed", text=MARKER):
    assert ledger.claim(key, text)[0]
    ledger.activate(key, sid)
    ledger.finish(key, status, {"answer": text} if status == "completed" else None)


def backup_stores(source, destination):
    destination.mkdir()
    for name in ("derived_embeddings.sqlite3", "orchestrator_operations.sqlite3"):
        with closing(sqlite3.connect(source / name)) as src, closing(sqlite3.connect(destination / name)) as dst:
            src.backup(dst)


def test_late_provider_result_cannot_repopulate_excluded_sequence(tmp_path):
    provider = BlockingProvider()
    index = DerivedEmbeddingIndex(tmp_path, provider)
    peer = DerivedEmbeddingIndex(tmp_path, Provider())
    assert peer.upsert(SID, 7, "action", KEEP)
    assert peer.upsert(SID, 8, "reason", KEEP)
    assert peer.upsert(OTHER, 7, "reason", KEEP)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(index.upsert, SID, 7, "reason", MARKER)
        try:
            assert provider.entered.wait(5)
            assert peer.purge_deleted_sequences(SID, [7]) == 1
        finally:
            provider.release.set()
        assert future.result(timeout=10) is False
    rows = read_rows(peer)
    assert [(r[0],r[1],r[2]) for r in rows] == [(OTHER,7,"reason"),(SID,8,"reason")]
    assert hashlib.sha256(MARKER.encode()).hexdigest() not in repr(rows)
    assert peer.purge_deleted_sequences(SID, [7]) == 0


def test_rebuild_and_background_queue_cannot_resurrect_exclusion(tmp_path):
    provider = Provider()
    history = HistoryStore(tmp_path)
    state = history.create(config_fingerprint="fixture", model_base_url="http://fixture", session_id=SID)
    def status(text):
        return history.record_event(state, "agent_status", {
            "action_index": 1, "situation": text, "action": text, "reason": text,
            "importance": "normal", "importance_rank": 1,
        })
    deleted = status(MARKER)
    retained = status(KEEP)
    index = DerivedEmbeddingIndex(tmp_path, provider)
    indexer = AsyncEmbeddingIndexer(index, ("reason", "action"))
    try:
        indexer.submit(deleted)
        indexer.submit(retained)
        indexer.flush(timeout=5)
        assert len(read_rows(index)) == 4
        assert index.purge_deleted_sequences(SID, [deleted.sequence]) == 2
        provider.calls.clear()
        # A stale durable event may still be queued until the full deletion
        # coordinator is implemented; the local derivative must not be rebuilt.
        indexer.submit(deleted)
        indexer.flush(timeout=5)
        assert MARKER not in provider.calls
        records = [(deleted.sequence, "reason", MARKER),
                   (retained.sequence, "reason", KEEP)]
        assert index.rebuild_session(SID, records) == 1
        assert MARKER not in provider.calls
        assert index.complete_through(SID) == retained.sequence
        assert [x.sequence for x in index.search(MARKER, session_id=SID)] == [retained.sequence]
        # This is deliberately partial deletion: the original is untouched.
        assert history.read_history_window(SID, start_sequence=deleted.sequence, limit=1) == [deleted]
    finally:
        indexer.close()


def test_exclusion_trigger_fences_older_sql_writer_and_cannot_be_removed(tmp_path):
    index = DerivedEmbeddingIndex(tmp_path, Provider())
    index.purge_deleted_sequences(SID, [2])
    with sqlite3.connect(index.path) as db:
        db.execute("INSERT OR REPLACE INTO embeddings VALUES (?,?,?,?,?)",
                   (SID, 2, "reason", "old_digest", "[1,2]"))
        db.execute("INSERT INTO embeddings VALUES (?,?,?,?,?)",
                   (SID, 3, "reason", "control_digest", "[2,1]"))
        db.execute("UPDATE embeddings SET sequence=2 WHERE session_id=? AND sequence=3", (SID,))
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            db.execute("DELETE FROM excluded_history_sequences WHERE session_id=?", (SID,))
    assert [(r[0],r[1]) for r in read_rows(index)] == [(SID,3)]
    with pytest.raises(ValueError):
        index.purge_deleted_sequences(SID, [True])
    with pytest.raises(ValueError):
        index.purge_deleted_sequences(SID, [2**63])


def test_terminal_operation_cannot_be_reactivated_or_overwritten(tmp_path):
    ledger = OrchestratorOperations(tmp_path)
    complete(ledger, "operation_fixture")
    peer = OrchestratorOperations(tmp_path)
    with pytest.raises(RuntimeError, match="activated again"):
        peer.activate("operation_fixture", SID)
    with pytest.raises(RuntimeError, match="overwritten"):
        peer.finish("operation_fixture", "outcome_unknown")
    peer.finish("operation_fixture", "completed", {"answer": MARKER})  # idempotent
    assert peer.get("operation_fixture")["result"] == {"answer":MARKER}
    with pytest.raises(ValueError):
        peer.bind_session("operation_fixture", OTHER)


@pytest.mark.parametrize("status", ["completed", "canceled", "outcome_unknown"])
def test_retired_operation_preserves_identity_and_refuses_every_replay(tmp_path, status):
    ledger = OrchestratorOperations(tmp_path)
    complete(ledger, "operation_fixture", status=status)
    complete(ledger, "operation_control", sid=OTHER, text=KEEP)
    with pytest.raises(ValueError):
        ledger.retire_terminal_payload("operation_fixture", expected_session_id=OTHER,
                                       expected_status=status)
    receipt = ledger.retire_terminal_payload("operation_fixture", expected_session_id=SID,
                                             expected_status=status)
    assert receipt == {"operation_id":"operation_fixture","status":status,"session_id":SID,
                       "cancel_requested":False,"result":None,"payload_retired":True}
    peer = OrchestratorOperations(tmp_path)
    with peer.connect() as db:
        row = db.execute("SELECT message,content_sha256,result_json FROM operations WHERE operation_id=?",
                         ("operation_fixture",)).fetchone()
        assert tuple(row) == ("","",None)
    assert peer.retire_terminal_payload("operation_fixture", expected_session_id=SID,
                                       expected_status=status) == receipt
    for attempt in (lambda: peer.claim("operation_fixture", MARKER),
                    lambda: peer.claim("operation_fixture", KEEP),
                    lambda: peer.activate("operation_fixture", SID),
                    lambda: peer.bind_session("operation_fixture", SID),
                    lambda: peer.finish("operation_fixture", "completed", {"answer":MARKER}),
                    lambda: peer.check_cancellation("operation_fixture")):
        with pytest.raises(OperationPayloadRetired):
            attempt()
    assert peer.cancel("operation_fixture") == receipt
    assert peer.get("operation_control")["result"] == {"answer":KEEP}
    service = CommunicationService.__new__(CommunicationService)
    service.orchestrator_operations = peer
    service._orchestrator_message_once = Mock()
    with pytest.raises(OperationPayloadRetired):
        service.orchestrator_message(MARKER, "operation_fixture")
    service._orchestrator_message_once.assert_not_called()


def test_active_or_unverified_operation_is_not_eligible_for_retirement(tmp_path):
    ledger = OrchestratorOperations(tmp_path)
    ledger.claim("operation_fixture", MARKER)
    ledger.activate("operation_fixture", SID)
    for status in ("accepted", "running", "completed"):
        with pytest.raises(ValueError):
            ledger.retire_terminal_payload("operation_fixture", expected_session_id=SID,
                                           expected_status=status)
    with ledger.connect() as db:
        row = db.execute("SELECT status,message FROM operations").fetchone()
    assert tuple(row) == ("running",MARKER)


def test_retired_receipt_is_fenced_against_legacy_sql_and_replace(tmp_path):
    ledger = OrchestratorOperations(tmp_path)
    complete(ledger, "operation_fixture")
    ledger.retire_terminal_payload("operation_fixture", expected_session_id=SID,
                                   expected_status="completed")
    with sqlite3.connect(ledger.path) as db:
        for sql in (
            "UPDATE operations SET message='RESTORED' WHERE operation_id='operation_fixture'",
            "UPDATE operations SET status='running' WHERE operation_id='operation_fixture'",
            "UPDATE operations SET payload_retired=0 WHERE operation_id='operation_fixture'",
            "UPDATE operations SET result_json='{}' WHERE operation_id='operation_fixture'",
            "DELETE FROM operations WHERE operation_id='operation_fixture'",
            """INSERT OR REPLACE INTO operations
                (operation_id,content_sha256,message,status,created,updated)
                VALUES('operation_fixture','old','old','accepted',1,1)""",
        ):
            with pytest.raises(sqlite3.IntegrityError, match="retired operation"):
                db.execute(sql)
    assert ledger.get("operation_fixture")["payload_retired"] is True


def test_migration_preserves_unversioned_operation_and_version_one_index(tmp_path):
    with sqlite3.connect(tmp_path/"orchestrator_operations.sqlite3") as db:
        db.execute(_OPERATION_MIGRATIONS[0][0])
        db.execute("""INSERT INTO operations
            (operation_id,content_sha256,message,status,session_id,result_json,created,updated)
            VALUES(?,?,?,?,?,?,?,?)""",
            ("old",hashlib.sha256(KEEP.encode()).hexdigest(),KEEP,"completed",SID,
             json.dumps({"answer":KEEP}),1,1))
    with sqlite3.connect(tmp_path/"derived_embeddings.sqlite3") as db:
        apply_sqlite_migrations(db, store_name="fixture old embedding", migrations=_EMBEDDING_INDEX_MIGRATIONS[:1])
        db.execute("INSERT INTO embeddings VALUES (?,?,?,?,?)",(SID,4,"reason","old","[0,1]"))
    ledger = OrchestratorOperations(tmp_path)
    index = DerivedEmbeddingIndex(tmp_path,Provider())
    assert ledger.claim("old", KEEP) == (False, {"operation_id":"old","status":"completed",
        "session_id":SID,"cancel_requested":False,"result":{"answer":KEEP}})
    assert read_rows(index) == [(SID,4,"reason","old","[0,1]")]
    assert index.purge_deleted_sequences(SID,[4]) == 1
    assert ledger.retire_terminal_payload("old",expected_session_id=SID,
                                          expected_status="completed")["payload_retired"]


def test_offline_restore_fence_rejects_pre_deletion_backup_and_preserves_controls(tmp_path):
    live=tmp_path/"fixture_live"
    ledger=OrchestratorOperations(live)
    index=DerivedEmbeddingIndex(live,Provider())
    complete(ledger,"operation_fixture")
    complete(ledger,"operation_control",sid=OTHER,text=KEEP)
    index.upsert(SID,7,"reason",MARKER)
    index.upsert(OTHER,7,"reason",KEEP)
    old=tmp_path/"old_backup"
    backup_stores(live,old)
    index.purge_deleted_sequences(SID,[7])
    ledger.retire_terminal_payload("operation_fixture",expected_session_id=SID,expected_status="completed")
    fence=capture_history_privacy_fence(live)
    encoded=json.dumps(fence.to_payload())
    assert MARKER not in encoded and hashlib.sha256(MARKER.encode()).hexdigest() not in encoded
    expected=HistoryPrivacyFence.from_payload(json.loads(encoded))
    assert expected==fence
    with pytest.raises(PrivacyRestoreError,match="restore excluded"):
        require_history_privacy_fence(old,expected)
    good=tmp_path/"new_backup"
    backup_stores(live,good)
    before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in good.glob("*.sqlite3")}
    require_history_privacy_fence(good,expected)
    after={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in good.glob("*.sqlite3")}
    assert before==after
    assert OrchestratorOperations(good).get("operation_control")["result"] == {"answer":KEEP}
    assert read_rows(DerivedEmbeddingIndex(good,Provider()))[0][:3] == (OTHER,7,"reason")
    # Keep the new embedding exclusion but restore only the pre-deletion ledger.
    mixed=tmp_path/"mixed_backup"
    backup_stores(live,mixed)
    with closing(sqlite3.connect(old/"orchestrator_operations.sqlite3")) as src, closing(sqlite3.connect(mixed/"orchestrator_operations.sqlite3")) as dst:
        src.backup(dst)
    with pytest.raises(PrivacyRestoreError,match="restore retired"):
        require_history_privacy_fence(mixed,expected)


def test_restore_fence_rejects_missing_store_trigger_and_changed_outcome(tmp_path):
    live=tmp_path/"fixture_live"
    ledger=OrchestratorOperations(live)
    index=DerivedEmbeddingIndex(live,Provider())
    complete(ledger,"operation_fixture")
    index.purge_deleted_sequences(SID,[7])
    ledger.retire_terminal_payload("operation_fixture",expected_session_id=SID,expected_status="completed")
    fence=capture_history_privacy_fence(live)
    absent=tmp_path/"absent"
    with pytest.raises(PrivacyRestoreError):
        require_history_privacy_fence(absent,fence)
    assert not absent.exists()
    changed=tmp_path/"changed"
    peer=OrchestratorOperations(changed)
    DerivedEmbeddingIndex(changed,Provider()).purge_deleted_sequences(SID,[7])
    complete(peer,"operation_fixture",status="canceled")
    peer.retire_terminal_payload("operation_fixture",expected_session_id=SID,expected_status="canceled")
    with pytest.raises(PrivacyRestoreError,match="restore retired"):
        require_history_privacy_fence(changed,fence)
    candidate=tmp_path/"missing_guard"
    backup_stores(live,candidate)
    with closing(sqlite3.connect(candidate/"derived_embeddings.sqlite3")) as db, db:
        db.execute("DROP TRIGGER embedding_excluded_insert")
    with pytest.raises(PrivacyRestoreError,match="write fences"):
        require_history_privacy_fence(candidate,fence)


def test_privacy_manifest_rejects_extra_payload_and_duplicate_identity():
    base={"version":1,"embedding_exclusions":[{"session_id":SID,"sequence":7}],
          "retired_operations":[]}
    with pytest.raises(ValueError):
        HistoryPrivacyFence.from_payload({**base,"message":MARKER})
    with pytest.raises(ValueError):
        HistoryPrivacyFence.from_payload({**base,"embedding_exclusions":base["embedding_exclusions"]*2})
    with pytest.raises(ValueError):
        HistoryPrivacyFence.from_payload({**base,"embedding_exclusions":[{"session_id":SID,"sequence":True}]})


@pytest.mark.parametrize("filename,table", [
    ("derived_embeddings.sqlite3", "embeddings"),
    ("orchestrator_operations.sqlite3", "operations"),
    ("history.sqlite3", "control_messages"),
])
@pytest.mark.parametrize("mutation", ["table", "column", "view", "trailing", "hardlink"])
def test_restore_rejects_unreviewed_database_content(tmp_path, filename, table, mutation):
    from swaag.history_privacy import capture_control_retirement_fence
    root = tmp_path / "candidate"
    root.mkdir()
    ledger = OrchestratorOperations(root)
    index = DerivedEmbeddingIndex(root, Provider())
    HistoryStore(root).create(config_fingerprint="fixture", model_base_url="http://fixture")
    complete(ledger, "operation_fixture")
    ledger.retire_terminal_payload("operation_fixture", expected_session_id=SID,
                                   expected_status="completed")
    index.purge_deleted_sequences(SID, [7])
    capture = (capture_control_retirement_fence if filename == "history.sqlite3"
               else capture_history_privacy_fence)
    capture(root)
    path = root / filename
    if mutation == "trailing":
        with path.open("ab") as out:
            out.write(MARKER.encode())
    elif mutation == "hardlink":
        import os
        os.link(path, tmp_path / "unreviewed-copy.sqlite3")
    else:
        with closing(sqlite3.connect(path)) as db, db:
            if mutation == "table":
                db.execute("CREATE TABLE unreviewed_copy(payload TEXT)")
                db.execute("INSERT INTO unreviewed_copy VALUES (?)", (MARKER,))
            elif mutation == "column":
                db.execute(f"ALTER TABLE {table} ADD COLUMN unreviewed_payload TEXT DEFAULT '{MARKER}'")
            else:
                db.execute(f"CREATE VIEW unreviewed_copy AS SELECT '{MARKER}' AS payload")
    before = {p.name: p.read_bytes() for p in root.glob("*.sqlite3*")}
    with pytest.raises(PrivacyRestoreError):
        capture(root)
    assert before == {p.name: p.read_bytes() for p in root.glob("*.sqlite3*")}


@pytest.mark.parametrize("suffix", ["-wal", "-shm", "-journal"])
def test_restore_requires_closed_snapshot_even_with_empty_sidecar(tmp_path, suffix):
    OrchestratorOperations(tmp_path)
    DerivedEmbeddingIndex(tmp_path, Provider())
    path = tmp_path / ("derived_embeddings.sqlite3" + suffix)
    path.touch(exist_ok=False)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    with pytest.raises(PrivacyRestoreError, match="sidecar"):
        capture_history_privacy_fence(tmp_path)
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
