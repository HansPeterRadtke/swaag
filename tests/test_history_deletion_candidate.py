"""Actual storage and reader checks of the bounded, non-executable staging workflow."""
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import shutil
from unittest.mock import Mock

import pytest

from swaag.events import (
    DELETION_CANDIDATE_MANIFEST, HISTORY_DELETION_GAP, EventSchemaError,
    compute_event_hash, create_event, verify_event_integrity,
)
from swaag.history import HistoryStore, HistoryCorruptionError, HistoryDeletionGapError
from swaag.history_archive import HistoryArchiveStore
from swaag.history_deletion_candidate import (
    CanonicalDeletionFence, DeletionCandidateError, EventDisposition,
    compile_canonical_deletion_candidate, require_canonical_deletion_candidate,
    stage_canonical_deletion_candidate, verify_canonical_deletion_candidate,
)
from swaag.runtime import AgentRuntime
from swaag.tools.registry import ToolRegistry
from swaag.utils import stable_json_dumps, utc_now_iso

SID = "session_deletion_fixture"
DELETION_ID = "deletion_" + "1a" * 16
ERASE = "PRIVATE_SYNTHETIC_DELETE_MARKER_9613"
KEEP = "UNCHANGED_INDEPENDENT_MESSAGE_9614"


def fixture_history(tmp_path):
    store = HistoryStore(tmp_path / "original")
    state = store.create(config_fingerprint="fixture", model_base_url="http://fixture",
                         session_id=SID, session_name="Independent fixture")
    def record(kind, payload):
        return store.record_event(state, kind, payload)
    def message(role, text, metadata=None):
        return record("message_added", {"message": {
            "role": role, "content": text, "created_at": utc_now_iso(),
            "name": None, "metadata": metadata or {},
        }})
    prefix = message("user", "Earlier independent record.")
    started = record("turn_started", {"turn_index": 1, "user_text": ERASE})
    selected = message("user", ERASE)
    store.enqueue_control_message(SID, ERASE, source="orchestrator_user",
                                  control_id="receipt_fixture")
    processed = record("control_message_processed", {
        "control_id": "receipt_fixture", "session_id": SID,
        "message": ERASE, "decision": {"selected": ERASE},
    })
    store.mark_control_message_processed(SID, "receipt_fixture")
    prompt = record("prompt_built", {
        "kind": "action", "prompt_mode": "standard", "contract": "fixture",
        "prompt": "Prompt includes " + ERASE, "components": [], "budget_report": {},
    })
    request = record("model_request_sent", {
        "kind": "action", "prompt_mode": "standard", "attempt": 1,
        "request": {"prompt": ERASE}, "budget_report": {},
    })
    response = record("model_response_received", {
        "kind": "action", "prompt_mode": "standard", "attempt": 1,
        "completion": {"text": ERASE},
    })
    reply = message("assistant", "Quoted " + ERASE,
                    {"source_message_event_sequence": selected.sequence,
                     "source_message_event_hash": selected.hash})
    finished = record("turn_finished", {
        "turn_index": 1, "assistant_text": "Quoted " + ERASE,
        "tool_steps": 0, "budget_reports": [],
    })
    retained = message("user", KEEP)
    terminal = record("error", {"operation": "fixture", "error_type": "Test", "error": KEEP})
    retired = {e.sequence for e in (started, selected, processed, prompt, request, response, reply, finished)}
    events = store.read_history(SID)
    return store, state, events, retired, (selected.sequence, reply.sequence), retained.sequence, prefix.sequence


def compile_fixture(fixture, retired=None, selected=None):
    _, _, events, default_retired, default_selected, _, _ = fixture
    retired = default_retired if retired is None else retired
    selected = default_selected if selected is None else selected
    return compile_canonical_deletion_candidate(
        events, session_id=SID, deletion_id=DELETION_ID,
        dispositions=[EventDisposition(e.sequence, e.hash, e.sequence in retired) for e in events],
        selected_message_sequences=selected)


def stage_fixture(tmp_path):
    fixture = fixture_history(tmp_path)
    events, fence = compile_fixture(fixture)
    destination = tmp_path / "candidate"
    stage_canonical_deletion_candidate(destination, events, fence)
    return fixture, events, fence, destination


def test_candidate_preserves_unaffected_exact_records_and_original(tmp_path):
    fixture = fixture_history(tmp_path)
    store, _, original, retired, _, _, _ = fixture
    before = store.history_path(SID).read_bytes()
    candidate, fence = compile_fixture(fixture)
    assert store.history_path(SID).read_bytes() == before
    assert len(candidate) == len(original)
    assert fence.gap_sequences == tuple(sorted(retired))
    assert fence.tail_hash != original[-1].hash
    assert ERASE not in stable_json_dumps(fence.to_payload())
    previous = None
    for old, new in zip(original, candidate):
        assert old.session_id == new.session_id and old.sequence == new.sequence
        assert old.timestamp == new.timestamp
        verify_event_integrity(new, previous)
        previous = new.hash
        if old.sequence in retired:
            assert new.event_type == HISTORY_DELETION_GAP
            assert new.payload == {"deletion_id": DELETION_ID}
            assert new.metadata == {}
            assert new.id != old.id
        else:
            assert (new.id, new.type, new.payload, new.metadata) == (
                old.id, old.type, old.payload, old.metadata)
    encoded = stable_json_dumps([asdict(e) for e in candidate])
    assert ERASE not in encoded and KEEP in encoded
    for old in original[min(retired) - 1:]:
        assert old.hash not in encoded
    assert store.read_history(SID) == original
    assert store.list_authoritative_control_messages(SID)[0]["message"] == ERASE


@pytest.mark.parametrize("reason", ["missing", "stale", "mixed", "unknown", "unselected"])
def test_candidate_requires_exact_review_and_selection(tmp_path, reason):
    fixture = fixture_history(tmp_path)
    _, _, original, retired, selected, keep, _ = fixture
    decisions = [EventDisposition(e.sequence, e.hash, e.sequence in retired) for e in original]
    if reason == "missing":
        decisions.pop()
    elif reason == "stale":
        decisions[-1] = replace(decisions[-1], expected_hash="0" * 64)
    elif reason == "mixed":
        original[-1] = replace(original[-1], session_id="session_other")
    elif reason == "unknown":
        selected = (*selected, 999)
    elif reason == "unselected":
        decisions[keep - 1] = replace(decisions[keep - 1], retire=True)
    with pytest.raises(DeletionCandidateError):
        compile_canonical_deletion_candidate(original, session_id=SID,
            deletion_id=DELETION_ID, dispositions=decisions, selected_message_sequences=selected)


def test_exact_copy_or_retired_reference_cannot_be_retained(tmp_path):
    fixture = fixture_history(tmp_path)
    store, state, original, retired, selected, _, _ = fixture
    prompt = next(e for e in original if e.type == "prompt_built")
    with pytest.raises(DeletionCandidateError, match="exact selected message text"):
        compile_fixture(fixture, retired=retired - {prompt.sequence})
    ref = store.record_event(state, "error", {
        "operation": "fixture", "error_type": "Test", "error": "derived independent wording",
    }, metadata={"source_event_references": [{
        "session_id": SID, "sequence": selected[0], "relationship": "source",
    }]})
    fixture = (store, state, store.read_history(SID), retired, selected, fixture[-2], fixture[-1])
    with pytest.raises(DeletionCandidateError, match="retired structured source"):
        compile_fixture(fixture)
    compiled, fence = compile_fixture(fixture, retired=retired | {ref.sequence})
    assert compiled[-1].type == HISTORY_DELETION_GAP


def test_retained_suffix_hash_reference_requires_reviewed_replacement(tmp_path):
    fixture = fixture_history(tmp_path)
    store, state, original, retired, selected, keep, _ = fixture
    store.record_event(state, "error", {
        "operation": "fixture", "error_type": "Test", "error": "reference",
    }, metadata={"source_event_hash": original[keep - 1].hash})
    fixture = (store, state, store.read_history(SID), retired, selected, keep, fixture[-1])
    with pytest.raises(DeletionCandidateError, match="superseded source identity"):
        compile_fixture(fixture)


def test_later_summary_with_no_provenance_cannot_be_retained(tmp_path):
    fixture = fixture_history(tmp_path)
    store, state, _, retired, selected, keep, prefix = fixture
    summary = store.record_event(state, "summary_created", {
        "source_message_count": 1,
        "summary_message": {"role": "summary", "content": "An unrelated-sounding paraphrase."},
        "summary_budget_report": {},
    })
    fixture = (store, state, store.read_history(SID), retired, selected, keep, prefix)
    with pytest.raises(DeletionCandidateError, match="later history projection"):
        compile_fixture(fixture)
    assert compile_fixture(fixture, retired=retired | {summary.sequence})[0][-1].type == HISTORY_DELETION_GAP


def test_stage_readers_and_recovery_boundaries(tmp_path, make_config):
    fixture, candidate, fence, root = stage_fixture(tmp_path)
    original_store, stale, original, retired, _, keep, _ = fixture
    config = make_config()
    config.sessions.root = root
    reader = HistoryStore(root)
    require_canonical_deletion_candidate(root, fence)
    assert reader.list_sessions() == [SID]
    assert reader.read_history(SID) == list(candidate)
    assert reader.read_history_window(SID, start_sequence=keep, limit=1) == [candidate[keep - 1]]
    assert list(reader.iter_history_reverse(SID, event_types=(HISTORY_DELETION_GAP,))) == [
        e for e in reversed(candidate) if e.type == HISTORY_DELETION_GAP]
    search = reader.query_history_details(SID, KEEP)
    assert any(KEEP in match["preview"] for match in search["matches"])
    assert ERASE not in stable_json_dumps(reader.query_history_details(SID, ERASE)["matches"])
    with reader._sqlite_connect() as db:
        for table in ("events", "events_fts"):
            rows = db.execute("SELECT * FROM " + table).fetchall()
            assert ERASE not in repr([tuple(row) for row in rows])
    # Even a direct read of an old derived state is not accepted as the
    # candidate's session metadata or authority.
    reader.history_index_path(SID).write_text(json.dumps({"session_name": ERASE}))
    assert ERASE not in repr(reader.list_session_entries())
    original_bytes = reader.history_path(SID).read_bytes()
    for attempt in (
        lambda: reader.create(config_fingerprint="x", model_base_url="http://fixture"),
        lambda: reader.rebuild_from_history(SID),
        lambda: reader.replay_window(SID, end_sequence=1),
        lambda: reader.read_authoritative_messages(SID),
        lambda: reader.has_unresolved_model_request(SID),
        lambda: list(reader.iter_verified_receipt_events_reverse(SID)),
        lambda: reader.enqueue_control_message(SID, "Replay the old action", control_id="receipt_fixture"),
        lambda: reader.list_pending_control_messages(SID),
        lambda: reader.list_authoritative_control_messages(SID),
        lambda: reader.record_event(stale, "error", {"operation":"fixture","error":"late","error_type":"Test"}),
        lambda: reader.set_active_run(SID, run_id="run_fixture", user_text="Replay"),
        lambda: reader.archive_session(SID, remove_active=False),
        lambda: reader.append_auxiliary_log("log.jsonl", {"text":"not allowed"}),
    ):
        with pytest.raises(HistoryDeletionGapError):
            attempt()
    assert reader.history_path(SID).read_bytes() == original_bytes
    assert original_store.read_history(SID) == original

    # Exercise actual tool dispatch but no model request or agent execution.
    config.embedding_index.enabled = True
    registry = ToolRegistry()
    semantic = Mock(side_effect=AssertionError("Model inference must not run across deletion gaps"))
    _, analysis = registry.dispatch("history_analyze", {
        "query": "What happened in the removed interval?", "session_ref": SID, "max_events": None,
    }, config, stale, semantic_call=semantic)
    semantic.assert_not_called()
    assert analysis.output["candidate_root_causes"] == []
    assert analysis.output["goal_constraints"] == []
    assert analysis.output["source_sequences"] == list(fence.gap_sequences)
    assert "cannot be established" in analysis.output["uncertainties"][0]
    assert ERASE not in analysis.display_text
    _, search_tool = registry.dispatch("history_search", {
        "query": KEEP, "session_ref": SID, "max_results": 5,
    }, config, stale)
    assert "disabled" in search_tool.output["semantic_index_error"]
    assert not search_tool.output["semantic_matches"]


def test_original_and_forged_generations_refused(tmp_path):
    fixture, candidate, fence, root = stage_fixture(tmp_path)
    original_store, _, original, *_ = fixture
    with pytest.raises(DeletionCandidateError):
        verify_canonical_deletion_candidate(original, fence)
    forged = list(candidate)
    gap_idx = fence.gap_sequences[0] - 1
    forged[gap_idx] = replace(forged[gap_idx], payload={"deletion_id": DELETION_ID, "text": ERASE})
    forged[gap_idx].hash = compute_event_hash(forged[gap_idx])
    with pytest.raises(DeletionCandidateError):
        verify_canonical_deletion_candidate(forged, fence)
    reader = HistoryStore(root)
    assert reader.read_history(SID) == list(candidate)
    # Simulate a stale backup accidentally replacing the candidate's journal.
    # Only the disposable staging root is modified.
    reader.history_path(SID).write_bytes(original_store.history_path(SID).read_bytes())
    with pytest.raises(DeletionCandidateError):
        require_canonical_deletion_candidate(root, fence)
    with pytest.raises(HistoryCorruptionError):
        reader.read_history(SID)


def test_stage_never_overwrites_and_interrupted_publication_is_refused(tmp_path, monkeypatch):
    from swaag import history_deletion_candidate as module
    fixture = fixture_history(tmp_path)
    candidate, fence = compile_fixture(fixture)
    existing = tmp_path / "existing"
    existing.mkdir()
    (existing / "control.txt").write_text(KEEP)
    with pytest.raises(FileExistsError):
        stage_canonical_deletion_candidate(existing, candidate, fence)
    assert (existing / "control.txt").read_text() == KEEP
    interrupted = tmp_path / "interrupted"
    def fail_link(*args, **kwargs):
        raise OSError("fixture interrupted before journal publication")
    with monkeypatch.context() as patch:
        patch.setattr(module.os, "link", fail_link)
        with pytest.raises(OSError, match="fixture interrupted"):
            stage_canonical_deletion_candidate(interrupted, candidate, fence)
    assert (interrupted / DELETION_CANDIDATE_MANIFEST).is_file()
    assert not (interrupted / SID / "complete_history.jsonl").exists()
    with pytest.raises(DeletionCandidateError):
        require_canonical_deletion_candidate(interrupted, fence)
    reader = HistoryStore(interrupted)
    with pytest.raises(HistoryCorruptionError):
        reader.list_sessions()
    with pytest.raises(HistoryDeletionGapError):
        reader.create(config_fingerprint="fixture", model_base_url="http://fixture")


def test_marker_is_not_an_ordinary_event_and_removal_of_quarantine_is_refused(tmp_path):
    fixture, candidate, fence, root = stage_fixture(tmp_path)
    reader = HistoryStore(root)
    assert reader.read_history(SID) == list(candidate)
    with pytest.raises(EventSchemaError):
        create_event(session_id=SID, sequence=2, event_type=HISTORY_DELETION_GAP,
                     payload={"deletion_id": DELETION_ID}, prev_hash="0"*64)
    with pytest.raises(ValueError):
        HistoryArchiveStore(tmp_path / "ordinary_archive").archive_events(SID, "fixture", candidate)
    (root / DELETION_CANDIDATE_MANIFEST).unlink()
    with pytest.raises(HistoryDeletionGapError):
        reader.read_history(SID)
    with pytest.raises(HistoryDeletionGapError):
        HistoryStore(root).rebuild_from_history(SID)
    with pytest.raises(HistoryDeletionGapError):
        reader.enqueue_control_message(SID, "do not replay", control_id="receipt_fixture")
    with pytest.raises(DeletionCandidateError):
        require_canonical_deletion_candidate(root, fence)


def test_manifest_has_strict_content_free_shape(tmp_path):
    fixture, candidate, fence, root = stage_fixture(tmp_path)
    assert CanonicalDeletionFence.from_payload(fence.to_payload()) == fence
    with pytest.raises(ValueError):
        CanonicalDeletionFence.from_payload({**fence.to_payload(), "deleted_text": ERASE})
    with pytest.raises(ValueError):
        CanonicalDeletionFence.from_payload({**fence.to_payload(), "gap_sequences": [True]})
    with pytest.raises(ValueError):
        CanonicalDeletionFence.from_payload({**fence.to_payload(), "gap_sequences": [2, 2]})


def test_exact_selected_digest_cannot_remain_in_retained_metadata(tmp_path):
    fixture = fixture_history(tmp_path)
    store, state, _, retired, selected, keep, prefix = fixture
    store.record_event(state, "error", {
        "operation": "fixture", "error_type": "Test", "error": "derived digest",
    }, metadata={"source_sha256": hashlib.sha256(ERASE.encode()).hexdigest()})
    fixture = (store, state, store.read_history(SID), retired, selected, keep, prefix)
    with pytest.raises(DeletionCandidateError, match="superseded source identity"):
        compile_fixture(fixture)


@pytest.mark.parametrize("target", ["event", "manifest"])
def test_candidate_rejects_duplicate_json_fields_hiding_erased_raw_bytes(tmp_path, target):
    _, events, fence, root = stage_fixture(tmp_path)
    if target == "event":
        source = root / SID / "complete_history.jsonl"
        rows = source.read_bytes().splitlines(keepends=True)
        index = fence.gap_sequences[0] - 1
        rows[index] = b'{"payload":{"discarded":"' + ERASE.encode() + b'"},' + rows[index][1:]
        # JSON normalization sees the same verified event, but raw bytes
        # contain deleted content. The candidate must reject this encoding.
        assert json.loads(rows[index]) == asdict(events[index])
        source.write_bytes(b"".join(rows))
    else:
        source = root / DELETION_CANDIDATE_MANIFEST
        original = source.read_bytes()
        source.write_bytes(b'{"deletion_id":"' + ERASE.encode() + b'",' + original[1:])
        assert json.loads(source.read_bytes()) == fence.to_payload()
    with pytest.raises(DeletionCandidateError, match="canonical encoding"):
        require_canonical_deletion_candidate(root, fence)
    with pytest.raises(HistoryCorruptionError):
        HistoryStore(root).read_history(SID)


def test_old_source_substitution_between_admission_and_indexing_is_refused(tmp_path, monkeypatch):
    fixture, candidate, fence, root = stage_fixture(tmp_path)
    original, *_ = fixture
    reader = HistoryStore(root)
    check = reader._require_candidate_session
    replaced = []
    def race(session_id):
        verified = check(session_id)
        if not replaced:
            reader.history_path(SID).write_bytes(original.history_path(SID).read_bytes())
            replaced.append(True)
        return verified
    with monkeypatch.context() as patch:
        patch.setattr(reader, "_require_candidate_session", race)
        with pytest.raises(HistoryCorruptionError):
            reader.read_history(SID)
    with reader._sqlite_connect() as db:
        assert db.execute("SELECT COUNT(*) FROM events WHERE session_id=?", (SID,)).fetchone()[0] == 0
    with pytest.raises(DeletionCandidateError):
        require_canonical_deletion_candidate(root, fence)
