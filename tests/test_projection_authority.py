"""Projection reuse must verify the exact canonical record before returning it."""
import json
import sqlite3
from dataclasses import replace
from pathlib import Path
import pytest
from swaag.history import HistoryStore, HistoryCorruptionError
from swaag.events import compute_event_hash
from swaag.utils import sha256_text, stable_json_dumps

@pytest.mark.parametrize("kind", ["tool", "runtime"])
@pytest.mark.parametrize("damage", ["alter_active", "omit_active", "retype_active", "alter_archive", "omit_archive"])
def test_projection_reuse_rejects_corrupted_source(tmp_path, kind, damage):
    store = HistoryStore(tmp_path/"history")
    state = store.create(config_fingerprint="fixture", model_base_url="http://fixture")
    sid = state.session_id
    source = store.record_event(state, "tool_result", {
        "tool_name": "read_file", "raw_input": {}, "validated_input": {},
        "output": {"text": "ORIGINAL_PRIVATE_FIXTURE"},
    })
    objective = sha256_text("fixed objective")
    if kind == "tool":
        event_type = "tool_result_projected"
        payload = {"source_event_sequence":source.sequence, "source_event_hash":source.hash,
            "tool_name":"read_file", "target_tokens":80, "original_tokens":200,
            "projected_tokens":40, "overflow_tokens":100, "objective_sha256":objective}
        def retrieve():
            return store.latest_tool_result_projection(sid, objective_sha256=objective,
                source_event_sequence=source.sequence, source_event_hash=source.hash,
                max_projected_tokens=80)
    else:
        event_type = "runtime_context_projected"
        source_digest = sha256_text("fixed source")
        payload = {"source_name":"snapshot", "source_sha256":source_digest,
            "objective_sha256":objective, "source_locator":{}, "source_tokens":200,
            "previous_tokens":200, "target_tokens":80, "projected_tokens":40,
            "overflow_tokens":100, "projection_budget_report":{}}
        def retrieve():
            return store.latest_runtime_context_projection(sid, source_name="snapshot",
                source_sha256=source_digest, objective_sha256=objective, max_projected_tokens=80)
    older = store.record_event(state,event_type,{**payload,"projection":"Older verified result"})
    latest = store.record_event(state,event_type,{**payload,"projection":"Newest verified result"})
    assert retrieve() == latest
    if damage in {"alter_archive", "omit_archive"}:
        archived = store.archive_session(sid, remove_active=True)
        path=Path(archived["shard_path"]); path.chmod(0o600)
        with sqlite3.connect(path) as db:
            if damage == "alter_archive":
                db.execute("UPDATE events SET payload_json=json_set(payload_json,'$.projection','FORGED') WHERE sequence=?",(latest.sequence,))
            else:
                db.execute("DELETE FROM events WHERE sequence=?", (latest.sequence,))
    else:
        with store._sqlite_connect() as db:
            if damage == "alter_active":
                db.execute("UPDATE events SET payload_json=json_set(payload_json,'$.projection','FORGED') WHERE session_id=? AND sequence=?",(sid,latest.sequence))
            elif damage == "retype_active":
                db.execute("UPDATE events SET event_type='error' WHERE session_id=? AND sequence=?", (sid,latest.sequence))
            else:
                db.execute("DELETE FROM events WHERE session_id=? AND sequence=?",(sid,latest.sequence))
    with pytest.raises(HistoryCorruptionError):
        retrieve()


@pytest.mark.parametrize("kind", ["tool", "runtime"])
def test_warm_projection_reuse_verifies_selected_identity_without_unrelated_body_decode(tmp_path, monkeypatch, kind):
    store = HistoryStore(tmp_path/"history")
    state = store.create(config_fingerprint="fixture", model_base_url="http://fixture")
    source = store.record_event(state, "error", {
        "operation":"fixture","error_type":"Fixture","error":"unrelated_large_body_" * 60000,
    })
    objective = sha256_text("fixed objective")
    if kind == "tool":
        event_type = "tool_result_projected"
        payload = {"source_event_sequence":source.sequence, "source_event_hash":source.hash,
            "tool_name":"read_file", "target_tokens":80, "original_tokens":200,
            "projected_tokens":40, "overflow_tokens":100, "objective_sha256":objective}
        def retrieve():
            return store.latest_tool_result_projection(state.session_id, objective_sha256=objective,
                source_event_sequence=source.sequence, source_event_hash=source.hash,
                max_projected_tokens=80)
    else:
        event_type = "runtime_context_projected"
        digest=sha256_text("fixed source")
        payload = {"source_name":"snapshot", "source_sha256":digest,
            "objective_sha256":objective, "source_locator":{}, "source_tokens":200,
            "previous_tokens":200, "target_tokens":80, "projected_tokens":40,
            "overflow_tokens":100, "projection_budget_report":{}}
        def retrieve():
            return store.latest_runtime_context_projection(state.session_id, source_name="snapshot",
                source_sha256=digest, objective_sha256=objective, max_projected_tokens=80)
    original=store.record_event(state,event_type,{**payload,"projection":"Verified projection"})
    # A newer valid projection for a different objective cannot supersede the
    # desired one. Its canonical identity is nevertheless checked first.
    store.record_event(state,event_type,{**payload,"objective_sha256":sha256_text("different"),
                                        "projection":"Not for this objective"})
    loads=json.loads
    def guard(text,*args,**kwargs):
        assert "unrelated_large_body_" not in text
        return loads(text,*args,**kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(json,"loads",guard)
        assert retrieve()==original
    forged=replace(original,payload={**original.payload,"projection":"COHERENT_FORGED"},hash="")
    forged.hash=compute_event_hash(forged)
    with store._sqlite_connect() as db:
        db.execute("UPDATE events SET payload_json=?,event_hash=? WHERE session_id=? AND sequence=?",
                   (stable_json_dumps(forged.payload),forged.hash,state.session_id,original.sequence))
    with pytest.raises(HistoryCorruptionError):
        retrieve()
