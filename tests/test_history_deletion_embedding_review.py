"""Exact original semantic-index review; synthetic local vectors only."""
from contextlib import closing
from dataclasses import replace
import hashlib
import json
import sqlite3

import pytest

from swaag.embedding_index import DerivedEmbeddingIndex
from swaag.history import HistoryStore
from swaag.history_deletion_candidate import EventDisposition, DeletionCandidateError
from swaag.history_deletion_review import compile_reviewed_projected_deletion
from tests.test_history_deletion_projection_review import inventory,refresh_events
from tests.test_history_deletion_mixed import build,tree,mutate,SID,ERASE,KEEP


class LocalVectorFixture:
    def embed(self,texts):
        return [[0.732159,-0.431875] if ERASE in text else [0.382941,0.933612]
                for text in texts]


def build_index(tmp_path):
    root,review,_=build(tmp_path)
    history=HistoryStore(root)
    state=history.rebuild_from_history(SID,prefer_checkpoint=False)
    def status(text):
        return history.record_event(state,"agent_status",{
            "action_index":1,"situation":text,"action":text,"reason":text,
            "importance":"normal","importance_rank":1})
    erased=status(ERASE)
    kept=status(KEEP)
    events=refresh_events(history,review)
    review["event_dispositions"]=[replace(d,retire=True) if d.sequence==erased.sequence else d
                                  for d in review["event_dispositions"]]
    index=DerivedEmbeddingIndex(root,LocalVectorFixture())
    for event in (erased,kept):
        for field in ("action","reason"):
            assert index.upsert(SID,event.sequence,field,event.payload[field])
    index.mark_complete_through(SID,len(events))
    index.path.chmod(0o600)
    return root,review,events,erased,kept


def test_present_embedding_store_requires_explicit_review(tmp_path):
    root,review,events,_,_=build_index(tmp_path)
    copies=inventory(root,events)
    before=tree(root)
    with pytest.raises(DeletionCandidateError,match="embedding"):
        compile_reviewed_projected_deletion(root,**review,projection_dispositions=copies)
    assert tree(root)==before and not (tmp_path/"candidate").exists()


from swaag.history_deletion_embeddings import EmbeddingSourceReview,EmbeddingRowDisposition
from swaag.history_deletion_admission import (
    CompositeDeletionFence,CompositeDeletionError,stage_composite_deletion_candidate,
    require_composite_deletion_candidate,
)
from swaag.utils import stable_json_dumps
from tests.test_history_deletion_mixed import review_rows,KEEP_OP


def original_index_review(root):
    path=root/"derived_embeddings.sqlite3"
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
        db.row_factory=sqlite3.Row
        rows=[EmbeddingRowDisposition(r["sequence"],r["field"],
                hashlib.sha256(stable_json_dumps(dict(r)).encode()).hexdigest())
              for r in db.execute("SELECT * FROM embeddings ORDER BY sequence,field")]
        cursor=db.execute("SELECT complete_through FROM indexed_sessions WHERE session_id=?",(SID,)).fetchone()
    return EmbeddingSourceReview(hashlib.sha256(path.read_bytes()).hexdigest(),
                                 tuple(rows),cursor[0] if cursor is not None else None)


def test_exact_embedding_inventory_is_rebuilt_without_old_vectors(tmp_path):
    root,review,events,erased,kept=build_index(tmp_path)
    copies=inventory(root,events)
    expected=original_index_review(root)
    before=tree(root)
    events2,fence,controls,ops=compile_reviewed_projected_deletion(
        root,**review,projection_dispositions=copies,embedding_review=expected)
    dest=tmp_path/"candidate"
    stage_composite_deletion_candidate(dest,events2,fence,retained_controls=controls,retained_operations=ops)
    require_composite_deletion_candidate(dest,CompositeDeletionFence.from_payload(fence.to_payload()))
    assert tree(root)==before
    assert {e.sequence for e in events2 if e.event_type=="history_entry_deleted"}==set(fence.canonical.gap_sequences)
    a=next(e for e in events if e.sequence==kept.sequence)
    b=next(e for e in events2 if e.sequence==kept.sequence)
    assert a.payload==b.payload and a.id==b.id
    with closing(sqlite3.connect((dest/"derived_embeddings.sqlite3").as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
        assert db.execute("SELECT * FROM embeddings").fetchall()==[]
        assert db.execute("SELECT * FROM indexed_sessions").fetchall()==[]
        assert db.execute("SELECT session_id,sequence FROM excluded_history_sequences ORDER BY sequence").fetchall()==[(SID,s) for s in fence.canonical.gap_sequences]
    markers=[ERASE,expected.expected_file_sha256,*[r.expected_row_sha256 for r in expected.rows],
             "[0.732159,-0.431875]","[0.382941,0.933612]"]
    assert all(m not in json.dumps(fence.to_payload()) for m in markers)
    for p in dest.rglob("*"):
        if p.is_file():assert all(m.encode() not in p.read_bytes() for m in markers)


@pytest.mark.parametrize("damage",[
    "missing_row","extra_row","stale_row","stale_file","wrong_cursor","absent_store",
    "wrong_text_hash","wrong_field","orphan_sequence","wrong_event_type","foreign_session",
    "invalid_vector","nonfinite_vector","boolean_vector","empty_vector","oversized_number","cursor_past_tail",
])
def test_reviewed_embedding_source_refuses_stale_or_unbound_inventory(tmp_path,damage):
    root,review,events,erased,kept=build_index(tmp_path)
    copies=inventory(root,events)
    path=root/"derived_embeddings.sqlite3"
    expected=original_index_review(root)
    if damage=="missing_row":
        expected=replace(expected,rows=expected.rows[1:])
    elif damage=="extra_row":
        expected=replace(expected,rows=(*expected.rows,EmbeddingRowDisposition(1,"unknown","a"*64)))
    elif damage=="stale_row":
        expected=replace(expected,rows=(replace(expected.rows[0],expected_row_sha256="b"*64),*expected.rows[1:]))
    elif damage=="stale_file":
        expected=replace(expected,expected_file_sha256="c"*64)
    elif damage=="wrong_cursor":
        expected=replace(expected,complete_through=0)
    elif damage=="absent_store":
        path.unlink()
    else:
        dbname=path.name
        if damage=="wrong_text_hash":
            sql="UPDATE embeddings SET text_hash=? WHERE sequence=? AND field='action'";args=("d"*64,kept.sequence)
        elif damage=="wrong_field":
            sql="UPDATE embeddings SET field=? WHERE sequence=? AND field='action'";args=("foreign_field",kept.sequence)
        elif damage in {"orphan_sequence","wrong_event_type"}:
            sql="UPDATE embeddings SET sequence=? WHERE sequence=? AND field='action'"
            args=(len(events)+1 if damage=="orphan_sequence" else 1,kept.sequence)
        elif damage=="foreign_session":
            sql="UPDATE embeddings SET session_id=? WHERE sequence=? AND field='action'";args=("other_session",kept.sequence)
        elif damage=="cursor_past_tail":
            sql="UPDATE indexed_sessions SET complete_through=?";args=(len(events)+1,)
        else:
            vector={"invalid_vector":'["unbound"]',"nonfinite_vector":"[1e9999]",
                    "boolean_vector":"[true,0]","empty_vector":"[]","oversized_number":"["+"9"*400+"]"}[damage]
            sql="UPDATE embeddings SET vector_json=? WHERE sequence=? AND field='action'";args=(vector,kept.sequence)
        mutate(root,dbname,sql,args)
        # Re-review the actual changed bytes and rows: invalid source
        # relationships must still fail, not merely the old digest.
        expected=original_index_review(root)
    before=tree(root)
    with pytest.raises(DeletionCandidateError):
        compile_reviewed_projected_deletion(root,**review,projection_dispositions=copies,embedding_review=expected)
    assert tree(root)==before


@pytest.mark.parametrize("location",["canonical","retained_receipt"])
def test_removed_embedding_digest_cannot_survive_as_commitment(tmp_path,location):
    root,review,events,_,_=build_index(tmp_path)
    expected=original_index_review(root)
    marker=expected.rows[0].expected_row_sha256
    if location=="canonical":
        store=HistoryStore(root)
        state=store.rebuild_from_history(SID,prefer_checkpoint=False)
        store.record_event(state,"error",{"operation":"fixture","error_type":"Fixture","error":marker})
        events=refresh_events(store,review)
    else:
        mutate(root,"orchestrator_operations.sqlite3","UPDATE operations SET result_json=? WHERE operation_id=?",
               (json.dumps({"source_embedding_hash":marker}),KEEP_OP))
        review_rows(root,review)
    copies=inventory(root,events)
    before=tree(root)
    with pytest.raises(DeletionCandidateError,match="erased or superseded source identity"):
        compile_reviewed_projected_deletion(root,**review,projection_dispositions=copies,embedding_review=expected)
    assert tree(root)==before


def test_valid_partial_embedding_cursor_is_explicitly_reviewed(tmp_path):
    root,review,events,_,_=build_index(tmp_path)
    mutate(root,"derived_embeddings.sqlite3","DELETE FROM indexed_sessions")
    expected=original_index_review(root)
    assert expected.complete_through is None
    before=tree(root)
    candidate,fence,controls,ops=compile_reviewed_projected_deletion(
        root,**review,projection_dispositions=inventory(root,events),embedding_review=expected)
    assert candidate and controls and ops and tree(root)==before


def test_embedding_review_has_strict_row_identity():
    row=EmbeddingRowDisposition(2,"reason","a"*64)
    with pytest.raises(ValueError):EmbeddingSourceReview("b"*64,(row,row),2)
    with pytest.raises(ValueError):EmbeddingSourceReview("b"*64,(row,),True)
    with pytest.raises(ValueError):EmbeddingRowDisposition(True,"reason","a"*64)

@pytest.mark.parametrize("encoding",["raw_text","decoded_array","decoded_number_format"])
def test_removed_embedding_vector_cannot_survive_as_exact_copy(tmp_path,encoding):
    root,review,events,_,_=build_index(tmp_path)
    expected=original_index_review(root)
    if encoding=="raw_text":
        result=json.dumps({"answer":"old vector [0.732159,-0.431875]"})
    elif encoding=="decoded_array":
        result=json.dumps({"answer":[0.732159,-0.431875]})
    else:
        result='{"answer":[7.32159e-1,-4.31875e-1]}'
    mutate(root,"orchestrator_operations.sqlite3","UPDATE operations SET result_json=? WHERE operation_id=?",
           (result,KEEP_OP))
    review_rows(root,review)
    before=tree(root)
    with pytest.raises(DeletionCandidateError):
        compile_reviewed_projected_deletion(root,**review,projection_dispositions=inventory(root,events),
                                            embedding_review=expected)
    assert tree(root)==before
