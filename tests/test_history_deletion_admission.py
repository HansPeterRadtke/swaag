"""Fresh offline generation bundle, exact logical stores and mixed-restore faults."""
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sqlite3

import pytest

from swaag.control_retirement import RetiredControl
from swaag.embedding_index import DerivedEmbeddingIndex
from swaag.events import DELETION_CANDIDATE_MANIFEST
from swaag.history import HistoryStore, HistoryDeletionGapError
from swaag.history_deletion_admission import (
    CompositeDeletionFence, CompositeDeletionError, RetiredControlRecord,
    RetiredOperationRecord, stage_composite_deletion_candidate,
    require_composite_deletion_candidate,
)
from swaag.history_deletion_candidate import DeletionCandidateError
from swaag.history_privacy import RetiredOperation
from swaag.orchestrator_operations import OrchestratorOperations
from swaag.utils import stable_json_dumps
from tests.test_history_deletion_candidate import (
    SID, ERASE, KEEP, fixture_history, compile_fixture,
)

CID = "receipt_fixture"
OPID = "operation_fixture"


class LocalVectors:
    def embed(self, texts):
        return [[1., 0.] for _ in texts]


def digest_tree(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


def original_fixture(tmp_path):
    fixture=fixture_history(tmp_path)
    store,state,original,_,_,_,_=fixture
    store.enqueue_control_message(SID, ERASE, control_id="canceled_fixture")
    assert store.cancel_pending_control_message(SID, "canceled_fixture")
    index=DerivedEmbeddingIndex(store.root, LocalVectors())
    assert index.upsert(SID, fixture[4][0], "reason", ERASE)
    ledger=OrchestratorOperations(store.root)
    for op,status in ((OPID,"completed"),("uncertain_fixture","outcome_unknown")):
        ledger.claim(op,ERASE)
        ledger.activate(op,SID)
        ledger.finish(op,status,{"answer":ERASE} if status=="completed" else None)
    with store._sqlite_connect() as db:
        controls=tuple(RetiredControlRecord(
            RetiredControl(row["session_id"],row["control_id"],row["status"]),
            row["created_at"],row["processed_at"],row["priority"])
            for row in db.execute("SELECT * FROM control_messages ORDER BY control_id"))
    with ledger.connect() as db:
        operations=tuple(RetiredOperationRecord(
            RetiredOperation(row["operation_id"],row["session_id"],row["status"],bool(row["cancel_requested"])),
            row["created"],row["updated"])
            for row in db.execute("SELECT * FROM operations ORDER BY operation_id"))
    events,canonical=compile_fixture(fixture)
    return fixture,events,CompositeDeletionFence(canonical,controls,operations)


def staged(tmp_path):
    fixture,events,fence=original_fixture(tmp_path)
    root=tmp_path/"candidate"
    before=digest_tree(fixture[0].root)
    stage_composite_deletion_candidate(root,events,fence)
    assert digest_tree(fixture[0].root)==before
    return fixture,events,fence,root


def mutate(root,name,sql,args=()):
    with sqlite3.connect(root/name) as db:
        db.execute(sql,args)
        db.commit()


def test_fresh_bundle_exact_rows_and_no_original_or_candidate_mutation(tmp_path):
    fixture,events,fence,root=staged(tmp_path)
    before=digest_tree(root)
    require_composite_deletion_candidate(root,fence)
    assert digest_tree(root)==before
    assert ERASE not in stable_json_dumps(fence.to_payload())
    assert CompositeDeletionFence.from_payload(json.loads(stable_json_dumps(fence.to_payload())))==fence
    assert ERASE not in (root/SID/"complete_history.jsonl").read_text()
    assert KEEP in (root/SID/"complete_history.jsonl").read_text()
    # Independent raw SQL readback of all supported payload tables.
    for name,tables in (
        ("history.sqlite3",("events","events_fts","control_messages")),
        ("derived_embeddings.sqlite3",("embeddings","excluded_history_sequences")),
        ("orchestrator_operations.sqlite3",("operations",)),
    ):
        with sqlite3.connect((root/name).as_uri()+"?mode=ro&immutable=1",uri=True) as db:
            for table in tables:
                rows=db.execute("SELECT * FROM "+table).fetchall()
                assert ERASE not in repr(rows)
    with sqlite3.connect((root/"history.sqlite3").as_uri()+"?mode=ro&immutable=1",uri=True) as db:
        assert db.execute("SELECT COUNT(*) FROM events").fetchone()[0]==len(events)
        assert db.execute("SELECT COUNT(*) FROM events_fts").fetchone()[0]==len(events)
        assert db.execute("SELECT COUNT(*) FROM control_messages WHERE payload_retired=1").fetchone()[0]==2
    with sqlite3.connect((root/"orchestrator_operations.sqlite3").as_uri()+"?mode=ro&immutable=1",uri=True) as db:
        assert db.execute("SELECT COUNT(*) FROM operations WHERE payload_retired=1").fetchone()[0]==2
    reader=HistoryStore(root)
    assert reader.read_history(SID)==list(events)
    assert any(KEEP in match["preview"] for match in reader.query_history_details(SID,KEEP)["matches"])
    with pytest.raises(HistoryDeletionGapError):
        reader.rebuild_from_history(SID)
    with pytest.raises(HistoryDeletionGapError):
        reader.enqueue_control_message(SID,"Never replay",control_id=CID)
    assert fixture[0].read_history(SID)==fixture[2]


@pytest.mark.parametrize("damage",[
    "missing_store","old_history","old_embeddings","old_operations",
    "event_payload","event_missing","extra_event","fts_payload","fts_missing",
    "fts_shadow_content","cursor","unknown_schema","old_trigger",
    "extra_control","control_timestamp","operation_timestamp","extra_operation",
    "embedding_payload","embedding_cursor","missing_exclusion","file_extent",
])
def test_mixed_stale_or_altered_store_refused_without_repair(tmp_path,damage):
    fixture,events,fence,root=staged(tmp_path)
    original=fixture[0].root
    gap=fence.canonical.gap_sequences[0]
    if damage=="missing_store":
        (root/"derived_embeddings.sqlite3").unlink()
    elif damage.startswith("old_") and damage!="old_trigger":
        name={"old_history":"history.sqlite3","old_embeddings":"derived_embeddings.sqlite3",
              "old_operations":"orchestrator_operations.sqlite3"}[damage]
        with sqlite3.connect(original/name) as src, sqlite3.connect(root/name) as dst:
            src.backup(dst)
    elif damage=="event_payload":
        # A duplicate key can leave logical JSON unchanged but retain raw bytes.
        mutate(root,"history.sqlite3","UPDATE events SET payload_json=? WHERE sequence=?",
               ('{"discarded":"'+ERASE+'","deletion_id":"'+fence.canonical.deletion_id+'"}',gap))
    elif damage=="event_missing":
        mutate(root,"history.sqlite3","DELETE FROM events WHERE sequence=?",(gap,))
    elif damage=="extra_event":
        mutate(root,"history.sqlite3","INSERT INTO events SELECT 'foreign',sequence,'foreign-id',timestamp,event_type,payload_json,metadata_json,prev_hash,event_hash FROM events WHERE sequence=1")
    elif damage=="fts_payload":
        mutate(root,"history.sqlite3","UPDATE events_fts SET content=? WHERE sequence=?",(ERASE,gap))
    elif damage=="fts_missing":
        mutate(root,"history.sqlite3","DELETE FROM events_fts WHERE sequence=?",(gap,))
    elif damage=="fts_shadow_content":
        # Shadow content may claim canonical rows while index terms differ.
        # First index erased text, then restore only its shadow content.
        path=root/"history.sqlite3"
        with sqlite3.connect(path) as db:
            rowid,content=db.execute("SELECT rowid,content FROM events_fts WHERE sequence=?",(gap,)).fetchone()
            db.execute("UPDATE events_fts SET content=? WHERE rowid=?",(ERASE,rowid))
            db.execute("UPDATE events_fts_content SET c3=? WHERE id=?",(content,rowid))
    elif damage=="cursor":
        mutate(root,"history.sqlite3","UPDATE indexed_sessions SET complete_through=0")
    elif damage=="unknown_schema":
        mutate(root,"history.sqlite3","CREATE TABLE hidden_copy(payload TEXT)")
    elif damage=="old_trigger":
        mutate(root,"orchestrator_operations.sqlite3","DROP TRIGGER retired_operation_immutable_insert")
    elif damage=="extra_control":
        mutate(root,"history.sqlite3","INSERT INTO control_messages(control_id,session_id,message,source,created_at) VALUES('unknown',?,'old payload','cli','x')",(SID,))
    elif damage=="control_timestamp":
        # Bypass the old writer fence in a disposable DB, then restore it
        # exactly: row-level verification must still detect the change.
        with sqlite3.connect(root/"history.sqlite3") as db:
            triggers = db.execute("SELECT name,sql FROM sqlite_schema WHERE name IN ('retired_control_shape','retired_control_immutable_update')").fetchall()
            assert len(triggers) == 2
            for name, _ in triggers:
                db.execute("DROP TRIGGER " + name)
            db.execute("UPDATE control_messages SET created_at='2025-01-01T00:00:00+00:00' WHERE control_id=?",(CID,))
            for _, trigger in triggers:
                db.execute(trigger)
    elif damage=="operation_timestamp":
        with sqlite3.connect(root/"orchestrator_operations.sqlite3") as db:
            trigger=db.execute("SELECT sql FROM sqlite_schema WHERE name='retired_operation_immutable_update'").fetchone()[0]
            db.execute("DROP TRIGGER retired_operation_immutable_update")
            db.execute("UPDATE operations SET updated=0 WHERE operation_id=?",(OPID,))
            db.execute(trigger)
    elif damage=="extra_operation":
        mutate(root,"orchestrator_operations.sqlite3","INSERT INTO operations(operation_id,content_sha256,message,status,created,updated) VALUES('foreign','hash','old payload','accepted',1,1)")
    elif damage=="embedding_payload":
        mutate(root,"derived_embeddings.sqlite3","INSERT INTO embeddings VALUES(?,1,'reason','old_digest','[1,0]')",(SID,))
    elif damage=="embedding_cursor":
        mutate(root,"derived_embeddings.sqlite3","INSERT INTO indexed_sessions VALUES(?,1)",(SID,))
    elif damage=="missing_exclusion":
        with sqlite3.connect(root/"derived_embeddings.sqlite3") as db:
            trigger=db.execute("SELECT sql FROM sqlite_schema WHERE name='embedding_exclusion_immutable_delete'").fetchone()[0]
            db.execute("DROP TRIGGER embedding_exclusion_immutable_delete")
            db.execute("DELETE FROM excluded_history_sequences WHERE sequence=?",(gap,))
            db.execute(trigger)
    elif damage=="file_extent":
        with (root/"derived_embeddings.sqlite3").open("ab") as stream:
            stream.write(ERASE.encode())
    before=digest_tree(root)
    with pytest.raises(DeletionCandidateError):
        require_composite_deletion_candidate(root,fence)
    assert digest_tree(root)==before


@pytest.mark.parametrize("damage",["legacy_inbox","legacy_state","other_session","wal","symlink","hardlink","public_mode","staging_file"])
def test_extra_file_or_unsafe_storage_is_not_silently_ignored(tmp_path,damage):
    _,_,fence,root=staged(tmp_path)
    if damage=="legacy_inbox":
        path=root/SID/"control_inbox"
        path.mkdir()
        (path/(CID+".json")).write_text(ERASE)
    elif damage=="legacy_state":
        (root/SID/"current_state.json").write_text(ERASE)
    elif damage=="other_session":
        (root/"session_other").mkdir()
    elif damage=="wal":
        (root/"history.sqlite3-wal").write_bytes(b"fixture")
    elif damage in {"symlink","hardlink"}:
        path=root/"history.sqlite3"
        outside=tmp_path/"outside.sqlite3"
        path.rename(outside)
        if damage=="symlink":path.symlink_to(outside)
        else:os.link(outside,path)
    elif damage=="public_mode":
        (root/"history.sqlite3").chmod(0o644)
    else:
        (root/SID/".candidate-history-staging").write_text(ERASE)
    with pytest.raises(CompositeDeletionError,match="candidate"):
        require_composite_deletion_candidate(root,fence)


def test_combined_manifest_requires_independent_exact_complete_inventory(tmp_path):
    _,_,fence,root=staged(tmp_path)
    with pytest.raises(TypeError):
        require_composite_deletion_candidate(root,fence.canonical)
    with pytest.raises(CompositeDeletionError):
        require_composite_deletion_candidate(root,replace(fence,controls=()))
    with pytest.raises(CompositeDeletionError):
        require_composite_deletion_candidate(root,replace(fence,operations=()))
    with pytest.raises(ValueError):
        replace(fence,controls=fence.controls+fence.controls)
    with pytest.raises(ValueError):
        replace(fence,operations=(replace(fence.operations[0],receipt=replace(
            fence.operations[0].receipt,session_id="other_session")),))
    with pytest.raises(ValueError):
        CompositeDeletionFence.from_payload({**fence.to_payload(),"deleted_message":ERASE})
    with pytest.raises(ValueError):
        RetiredControlRecord(fence.controls[0].receipt, "2026-01-01X00:00:00+00:00",
                             fence.controls[0].processed_at,0)


def test_interrupted_composite_stage_cannot_be_admitted_or_overwritten(tmp_path,monkeypatch):
    from swaag import history_deletion_admission as module
    fixture,events,fence=original_fixture(tmp_path)
    root=tmp_path/"candidate"
    before=digest_tree(fixture[0].root)
    original=module._new_database
    def fail(path):
        if path.name=="derived_embeddings.sqlite3":
            raise OSError("fixture stopped after canonical and index")
        return original(path)
    with monkeypatch.context() as patch:
        patch.setattr(module,"_new_database",fail)
        with pytest.raises(OSError,match="fixture stopped"):
            stage_composite_deletion_candidate(root,events,fence)
    assert (root/DELETION_CANDIDATE_MANIFEST).is_file()
    assert (root/"history.sqlite3").is_file()
    with pytest.raises(CompositeDeletionError):
        require_composite_deletion_candidate(root,fence)
    partial=digest_tree(root)
    with pytest.raises(FileExistsError):
        stage_composite_deletion_candidate(root,events,fence)
    assert digest_tree(root)==partial
    assert digest_tree(fixture[0].root)==before
