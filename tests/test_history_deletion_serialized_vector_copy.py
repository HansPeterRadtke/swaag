"""Recognize known exact numeric vectors inside whole JSON text values."""
from dataclasses import replace
import json

import pytest

from swaag.history import HistoryStore
from swaag.history_deletion_candidate import DeletionCandidateError
from swaag.history_deletion_review import compile_reviewed_projected_deletion
from swaag.history_deletion_bundle import compile_reviewed_integrated_deletion
from swaag.history_deletion_admission import CompositeDeletionError
from swaag.history_deletion_embeddings import require_no_retired_vector_copy, _vector_signature
from tests.test_history_deletion_embedding_review import build_index, original_index_review
from tests.test_history_deletion_projection_review import inventory, refresh_events
from tests.test_history_deletion_mixed import SID, KEEP_OP, mutate, review_rows, tree
from tests.test_history_deletion_bundle import build as build_bundle
from tests.test_history_deletion_execution import read_rows, snapshot, digest

# Exact same finite numeric values, deliberately different text formatting.
COPY="  [7.32159e-1, -4.31875e-1]  "
SIGNATURES=frozenset({_vector_signature([0.732159,-0.431875])})


def test_retired_vector_in_whole_json_canonical_text(tmp_path):
    root,review,events,_,_=build_index(tmp_path)
    store=HistoryStore(root)
    state=store.rebuild_from_history(SID,prefer_checkpoint=False)
    store.record_event(state,"error",{"operation":"fixture","error_type":"Fixture","error":COPY})
    events=refresh_events(store,review)
    before=tree(root)
    with pytest.raises(DeletionCandidateError,match="retired embedding vector"):
        compile_reviewed_projected_deletion(root,**review,projection_dispositions=inventory(root,events),
                                            embedding_review=original_index_review(root))
    assert tree(root)==before


@pytest.mark.parametrize("encoding",["value","nested","quoted","key"])
def test_retired_vector_in_retained_receipt_serialization(tmp_path,encoding):
    root,review,events,_,_=build_index(tmp_path)
    content={
        "value":{"answer":COPY},
        "nested":{"answer":json.dumps({"inner":COPY})},
        "quoted":{"answer":json.dumps(COPY)},
        "key":{"answer":{COPY:"unrelated label"}},
    }[encoding]
    mutate(root,"orchestrator_operations.sqlite3","UPDATE operations SET result_json=? WHERE operation_id=?",
           (json.dumps(content),KEEP_OP))
    review_rows(root,review)
    before=tree(root)
    with pytest.raises(DeletionCandidateError,match="retired embedding vector"):
        compile_reviewed_projected_deletion(root,**review,projection_dispositions=inventory(root,events),
                                            embedding_review=original_index_review(root))
    assert tree(root)==before


def test_retired_vector_in_integrated_worker_serialization(tmp_path):
    root,review,_=build_bundle(tmp_path,"retired_vector_copy")
    old=read_rows(root)["worker_events"]
    key=next(k for k,r in old.items() if r["event_type"]=="worker_diagnostic")
    payload=json.dumps({"diagnostic":json.dumps({"nested":COPY})})
    mutate(root,"workers.sqlite3","UPDATE worker_events SET payload_json=? WHERE worker_id=? AND sequence=?",
           (payload,*key))
    actual=read_rows(root)["worker_events"][key]
    review["execution_row_dispositions"]=[
        replace(r,expected_sha256=digest(actual)) if r.table=="worker_events" and r.key==key else r
        for r in review["execution_row_dispositions"]]
    before=snapshot(root)
    with pytest.raises(DeletionCandidateError,match="retired embedding vector"):
        compile_reviewed_integrated_deletion(root,**review)
    assert snapshot(root)==before


@pytest.mark.parametrize("value",[
    "ordinary bracketed prose [not a document]",
    "[not json]",
    "[0.732159, -0.431874]",
    {"answer":"[true,-0.431875]"},
    {"answer":json.dumps({"v":[0.382941,0.933612]})},
    {"answer":json.dumps({"nested":"unrelated ordinary text"})},
    {"ordinary key":json.dumps("ordinary quoted text")},
])
def test_unrelated_or_non_json_text_remains_unrelated(value):
    require_no_retired_vector_copy(value,SIGNATURES)


@pytest.mark.parametrize("value",[
    '{"duplicate":[0.1,0.2],"duplicate":[0.3,0.4]}',
    '[NaN, 0]',
    '[1e9999, 0]',
])
def test_unsupported_json_is_not_silently_admitted(value):
    with pytest.raises(CompositeDeletionError,match="unsupported"):
        require_no_retired_vector_copy(value,SIGNATURES)


def test_decoding_depth_and_aggregate_character_bounds(monkeypatch):
    import swaag.history_deletion_embeddings as module
    monkeypatch.setattr(module,"_MAX_COPY_JSON_DECODINGS",2)
    with pytest.raises(CompositeDeletionError,match="decoding bound"):
        require_no_retired_vector_copy(json.dumps(json.dumps("[0.1,0.2]")),SIGNATURES)
    monkeypatch.setattr(module,"_MAX_COPY_JSON_CHARS",14)
    with pytest.raises(CompositeDeletionError,match="decoding bound"):
        require_no_retired_vector_copy(["[0.1,0.2]","[0.3,0.4]"],SIGNATURES)
    # No retired vector signatures means no extra decoding work or new guard.
    require_no_retired_vector_copy("["+"1"*100+"]",frozenset())
