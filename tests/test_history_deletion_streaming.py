"""Private canonical stream qualification: parity, actual large files and failures."""
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
try:
    import resource
except ImportError:
    resource = None
import tracemalloc
import time

import pytest

from swaag.events import (
    DELETION_CANDIDATE_MANIFEST, HISTORY_DELETION_GAP, create_event,
    compute_event_hash, verify_event_integrity,
)
from swaag.history import HistoryStore, HistoryDeletionGapError
from swaag.history_deletion_candidate import (
    DeletionCandidateError, EventDisposition, _encoded, _MAX_BYTES,
    compile_canonical_deletion_candidate, require_canonical_deletion_candidate,
)
from swaag.history_deletion_streaming import (
    StreamingCanonicalDeletionFence, require_streaming_canonical_deletion_candidate,
    read_streaming_canonical_deletion_window,
    stage_streaming_canonical_deletion_candidate,
)
from swaag.types import HistoryEvent
from swaag.workers import WorkerStore
from tests.test_history_deletion_candidate import SID, DELETION_ID, ERASE, KEEP, fixture_history


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_source(path, events):
    with path.open("xb") as stream:
        path.chmod(0o600)
        for event in events:
            stream.write(_encoded(event))
    return sha(path)


@pytest.fixture
def reviewed(tmp_path):
    fixture = fixture_history(tmp_path)
    _, _, events, retired, selected, *_ = fixture
    source = tmp_path / "closed-original.jsonl"
    digest = write_source(source, events)
    args = {"session_id": SID, "deletion_id": DELETION_ID,
            "dispositions": [EventDisposition(e.sequence, e.hash, e.sequence in retired)
                             for e in events],
            "selected_message_sequences": selected, "source_sha256": digest}
    return source, args, events


def test_small_stream_matches_existing_compiler_exactly(tmp_path, reviewed):
    source, args, events = reviewed
    original = source.read_bytes()
    dest = tmp_path / "candidate"
    fence = stage_streaming_canonical_deletion_candidate(source, dest, **args)
    old_events, old_fence = compile_canonical_deletion_candidate(
        events, **{k: v for k, v in args.items() if k != "source_sha256"})
    actual = dest / SID / "complete_history.jsonl"
    assert fence.canonical == old_fence
    assert actual.read_bytes() == b"".join(_encoded(e) for e in old_events)
    assert source.read_bytes() == original and ERASE.encode() not in actual.read_bytes()
    trusted = StreamingCanonicalDeletionFence.from_payload(json.loads(json.dumps(fence.to_payload())))
    assert trusted == fence
    require_streaming_canonical_deletion_candidate(dest, trusted)
    require_canonical_deletion_candidate(dest, old_fence)
    assert HistoryStore(dest).read_history(SID) == list(old_events)
    assert read_streaming_canonical_deletion_window(dest, trusted, start_sequence=2, limit=3) == old_events[1:4]
    assert read_streaming_canonical_deletion_window(dest, trusted,
        start_sequence=len(old_events), limit=20) == old_events[-1:]
    with pytest.raises(RuntimeError, match="quarantined"):
        WorkerStore(dest)
    with pytest.raises(HistoryDeletionGapError):
        HistoryStore(dest).rebuild_from_history(SID)


@pytest.mark.parametrize("damage", ["wrong_digest", "missing_review", "stale_review",
    "unselected_message", "duplicate_key", "partial_line", "linked_source",
    "hardlinked_source", "record_bound", "selected_bound"])
def test_stream_source_review_refuses_before_staging(tmp_path, reviewed, monkeypatch, damage):
    from swaag import history_deletion_streaming as module
    source, args, events = reviewed
    args = dict(args)
    if damage == "wrong_digest":
        args["source_sha256"] = "0" * 64
    elif damage == "missing_review":
        args["dispositions"] = args["dispositions"][:-1]
    elif damage == "stale_review":
        args["dispositions"][-1] = replace(args["dispositions"][-1], expected_hash="0" * 64)
    elif damage == "unselected_message":
        seq = next(e.sequence for e in events if e.type == "message_added" and e.payload["message"]["content"] == KEEP)
        args["dispositions"][seq - 1] = replace(args["dispositions"][seq - 1], retire=True)
    elif damage == "duplicate_key":
        raw = source.read_bytes()
        source.write_bytes(raw.replace(b'{"hash":', b'{"hash":"discarded fixture","hash":', 1))
        assert source.read_bytes() != raw
        args["source_sha256"] = sha(source)
    elif damage == "partial_line":
        source.write_bytes(source.read_bytes()[:-1])
        args["source_sha256"] = sha(source)
    elif damage == "linked_source":
        real = tmp_path / "actual.jsonl"
        source.rename(real)
        source.symlink_to(real)
    elif damage == "hardlinked_source":
        os.link(source, tmp_path / "second-name.jsonl")
    elif damage == "record_bound":
        monkeypatch.setattr(module, "_MAX_RECORD_BYTES", 100)
    elif damage == "selected_bound":
        monkeypatch.setattr(module, "_MAX_SELECTED_BYTES", 1)
    original = sha(source)
    dest = tmp_path / "candidate"
    with pytest.raises(DeletionCandidateError):
        stage_streaming_canonical_deletion_candidate(source, dest, **args)
    assert not dest.exists() and sha(source) == original


def test_recognized_residue_refuses_quarantined_stage(tmp_path, reviewed):
    source, args, events = reviewed
    seq = next(e.sequence for e in events if e.type == "prompt_built")
    args["dispositions"][seq - 1] = replace(args["dispositions"][seq - 1], retire=False)
    before = sha(source)
    dest = tmp_path / "candidate"
    with pytest.raises(DeletionCandidateError, match="exact selected message text"):
        stage_streaming_canonical_deletion_candidate(source, dest, **args)
    assert sha(source) == before
    assert (dest / DELETION_CANDIDATE_MANIFEST).is_file()
    assert not (dest / SID / "complete_history.jsonl").exists()
    with pytest.raises(RuntimeError, match="quarantined"):
        WorkerStore(dest)


def test_later_summary_and_superseded_hash_are_refused(tmp_path, reviewed):
    source, args, events = reviewed
    for name, kind, payload, metadata in (
        ("summary", "summary_created", {"source_message_count": 1,
            "summary_message": {"role": "summary", "content": "independent-looking"},
            "summary_budget_report": {}}, {}),
        ("hash", "error", {"operation": "fixture", "error_type": "Test", "error": "reference"},
            {"source_event_hash": events[-1].hash}),
    ):
        added = create_event(session_id=SID, sequence=len(events)+1, event_type=kind,
                             payload=payload, metadata=metadata, prev_hash=events[-1].hash)
        file = tmp_path / (name + ".jsonl")
        changed = dict(args, source_sha256=write_source(file, [*events, added]),
            dispositions=[*args["dispositions"], EventDisposition(added.sequence, added.hash, False)])
        with pytest.raises(DeletionCandidateError, match="later history projection|superseded source identity"):
            stage_streaming_canonical_deletion_candidate(file, tmp_path/name, **changed)
        assert not (tmp_path/name/SID/"complete_history.jsonl").exists()


@pytest.mark.parametrize("damage", ["extra_file", "changed_journal", "wrong_fence",
                                    "changed_manifest", "linked_journal", "hardlinked_journal"])
def test_exact_stream_admission_refuses_changed_artifact(tmp_path, reviewed, damage):
    source, args, _ = reviewed
    dest = tmp_path / "candidate"
    fence = stage_streaming_canonical_deletion_candidate(source, dest, **args)
    path = dest / SID / "complete_history.jsonl"
    if damage == "extra_file":
        (dest / SID / "unreviewed").write_bytes(b"fixture")
    elif damage == "changed_journal":
        with path.open("ab") as stream:
            stream.write(b" ")
    elif damage == "wrong_fence":
        fence = replace(fence, sha256="0" * 64)
    elif damage == "changed_manifest":
        (dest / DELETION_CANDIDATE_MANIFEST).write_text("{}")
    elif damage == "linked_journal":
        real = tmp_path / "actual.jsonl"
        path.rename(real)
        path.symlink_to(real)
    else:
        os.link(path, tmp_path / "second-name.jsonl")
    before = sha(path)
    with pytest.raises(DeletionCandidateError):
        require_streaming_canonical_deletion_candidate(dest, fence)
    assert sha(path) == before and sha(source) == args["source_sha256"]


def test_source_change_between_passes_never_publishes(tmp_path, reviewed, monkeypatch):
    from swaag import history_deletion_streaming as module
    source, args, _ = reviewed
    dest = tmp_path / "candidate"
    write = module._write_new
    def changed(path, chunks):
        if path.name == ".candidate-history-staging":
            with source.open("ab") as stream:
                stream.write(b"\n")
        return write(path, chunks)
    monkeypatch.setattr(module, "_write_new", changed)
    with pytest.raises(DeletionCandidateError, match="changed before reading"):
        stage_streaming_canonical_deletion_candidate(source, dest, **args)
    assert (dest / DELETION_CANDIDATE_MANIFEST).is_file()
    assert not (dest / SID / "complete_history.jsonl").exists()


def test_interrupted_manifest_publication_is_not_admitted(tmp_path, reviewed, monkeypatch):
    from swaag import history_deletion_streaming as module
    source, args, _ = reviewed
    dest = tmp_path / "candidate"
    write = module._write_new
    def interrupted(path, chunks):
        if path.name == ".candidate-manifest-staging":
            raise OSError("controlled interruption before final manifest")
        return write(path, chunks)
    monkeypatch.setattr(module, "_write_new", interrupted)
    with pytest.raises(DeletionCandidateError):
        stage_streaming_canonical_deletion_candidate(source, dest, **args)
    assert (dest / SID / "complete_history.jsonl").is_file()
    assert (dest / DELETION_CANDIDATE_MANIFEST).read_bytes() == module._INCOMPLETE
    with pytest.raises(RuntimeError, match="quarantined"):
        WorkerStore(dest)
    with pytest.raises((HistoryDeletionGapError, RuntimeError)):
        HistoryStore(dest).list_session_entries()
    with pytest.raises(FileExistsError):
        stage_streaming_canonical_deletion_candidate(source, dest, **args)
    assert sha(source) == args["source_sha256"]


def test_window_refuses_tampered_suffix_before_returning_valid_prefix(tmp_path, reviewed):
    source, args, _ = reviewed
    dest = tmp_path / "candidate"
    fence = stage_streaming_canonical_deletion_candidate(source, dest, **args)
    expected = read_streaming_canonical_deletion_window(dest, fence, limit=1)
    assert expected[0].sequence == 1
    journal = dest / SID / "complete_history.jsonl"
    raw = journal.read_bytes()
    lines = raw.splitlines(keepends=True)
    # Change only the last record, preserving extent and the exact first
    # requested record. The selected prefix alone is not sufficient proof.
    changed = lines[-1].replace(KEEP.encode(), b"X" * len(KEEP), 1)
    assert changed != lines[-1] and len(changed) == len(lines[-1])
    journal.write_bytes(b"".join([*lines[:-1], changed]))
    with pytest.raises(DeletionCandidateError):
        read_streaming_canonical_deletion_window(dest, fence, limit=1)


@pytest.mark.parametrize("kwargs", [
    {"start_sequence": 0}, {"start_sequence": True}, {"start_sequence": 100000},
    {"limit": 0}, {"limit": 257}, {"max_bytes": 0}, {"max_bytes": 8*1024*1024+1},
])
def test_window_refuses_invalid_request(tmp_path, reviewed, kwargs):
    source, args, _ = reviewed
    dest = tmp_path / "candidate"
    fence = stage_streaming_canonical_deletion_candidate(source, dest, **args)
    with pytest.raises(ValueError, match="window request"):
        read_streaming_canonical_deletion_window(dest, fence, **kwargs)


def test_window_refuses_overbudget_instead_of_truncating(tmp_path, reviewed):
    source, args, _ = reviewed
    dest = tmp_path / "candidate"
    fence = stage_streaming_canonical_deletion_candidate(source, dest, **args)
    with pytest.raises(DeletionCandidateError, match="byte budget"):
        read_streaming_canonical_deletion_window(dest, fence, limit=2, max_bytes=1)
    assert len(read_streaming_canonical_deletion_window(dest, fence, limit=2)) == 2


def test_large_stream_beyond_legacy_limit(tmp_path):
    """Retained output remains >64 MiB. Generate one record at a time."""
    stamp = "2026-01-02T03:04:05+00:00"
    source = tmp_path / "large-original.jsonl"
    decisions = []
    digest = hashlib.sha256()
    previous = None
    with source.open("xb") as stream:
        source.chmod(0o600)
        for n in range(1, 79):
            if n == 1:
                kind, payload = "session_created", {"session_id": SID,
                    "config_fingerprint": "large-fixture", "model_base_url": "fixture", "created_at": stamp}
            elif n == 2:
                kind, payload = "message_added", {"message": {"role": "user", "content": ERASE,
                    "created_at": stamp, "name": None, "metadata": {}}}
            else:
                kind, payload = "error", {"operation": "fixture", "error_type": "Test",
                    "error": f"retained-block-{n}:" + "x" * (1024 * 1024)}
            event = create_event(session_id=SID, sequence=n, event_type=kind, payload=payload,
                                 prev_hash=previous, timestamp=stamp)
            event.id = "event_" + f"{n:012x}"
            event.hash = compute_event_hash(event)
            raw = _encoded(event)
            stream.write(raw); digest.update(raw)
            decisions.append(EventDisposition(n, event.hash, n == 2))
            previous = event.hash
    del event, payload, raw
    assert source.stat().st_size > 75_065_298
    dest = tmp_path / "large-candidate"
    started = time.monotonic()
    tracemalloc.start()
    try:
        fence = stage_streaming_canonical_deletion_candidate(
            source, dest, session_id=SID, deletion_id=DELETION_ID, dispositions=decisions,
            selected_message_sequences=(2,), source_sha256=digest.hexdigest())
        stage_seconds = time.monotonic() - started
        t = time.monotonic()
        require_streaming_canonical_deletion_candidate(dest, fence)
        admission_seconds = time.monotonic() - t
        t = time.monotonic()
        window = read_streaming_canonical_deletion_window(dest, fence, start_sequence=77, limit=2)
        window_seconds = time.monotonic() - t
        assert [event.sequence for event in window] == [77, 78]
        assert window[-1].payload["error"].startswith("retained-block-78:")
        del window
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # The fixture has 76 MiB retained text, but no full-journal payload list.
    assert peak < 40 * 1024 * 1024
    journal = dest / SID / "complete_history.jsonl"
    assert fence.byte_count == journal.stat().st_size > _MAX_BYTES
    assert fence.sha256 == sha(journal) and sha(source) == digest.hexdigest()
    assert fence.canonical.event_count == 78 and fence.canonical.gap_sequences == (2,)
    with pytest.raises(DeletionCandidateError, match="supported bound"):
        require_canonical_deletion_candidate(dest, fence.canonical)
    with pytest.raises(HistoryDeletionGapError):
        HistoryStore(dest).rebuild_from_history(SID)
    with pytest.raises(RuntimeError, match="quarantined"):
        WorkerStore(dest)
    # Independent byte scan of every record; no aggregate source/result list.
    previous = None
    retained = 0
    with source.open("rb") as original, journal.open("rb") as result:
        for i, (a, b) in enumerate(zip(original, result, strict=True), 1):
            old, new = HistoryEvent(**json.loads(a)), HistoryEvent(**json.loads(b))
            verify_event_integrity(new, previous)
            previous = new.hash
            assert old.sequence == new.sequence == i and old.timestamp == new.timestamp
            assert ERASE.encode() not in b
            if i == 2:
                assert new.type == HISTORY_DELETION_GAP and new.payload == {"deletion_id": DELETION_ID}
            else:
                assert (old.id, old.type, old.payload, old.metadata) == (new.id, new.type, new.payload, new.metadata)
                retained += 1
    assert retained == 77 and previous == fence.canonical.tail_hash
    (tmp_path / "large-stream-measurement.json").write_text(json.dumps({
        "source_bytes": source.stat().st_size, "source_sha256": digest.hexdigest(),
        "candidate_bytes": fence.byte_count, "candidate_sha256": fence.sha256,
        "events": fence.canonical.event_count, "retained": retained,
        "gaps": list(fence.canonical.gap_sequences), "stage_seconds": stage_seconds,
        "admission_seconds": admission_seconds, "window_seconds": window_seconds,
        "verified_window_sequences": [77, 78], "traced_python_peak_bytes": peak,
        "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if resource else None,
        "fence": fence.to_payload(), "legacy_reader_refused": True,
    }, indent=2) + "\n")
