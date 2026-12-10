"""Actual archive writer plus bounded, independent offline source review."""
from contextlib import closing
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sqlite3

import pytest

from swaag.history import HistoryStore, HistoryDeletionGapError
from swaag.history_deletion_admission import (
    CompositeDeletionError, CompositeDeletionFence,
    stage_composite_deletion_candidate, require_composite_deletion_candidate,
)
from swaag.history_deletion_archive import ArchiveSourceReview
from swaag.history_deletion_candidate import DeletionCandidateError
from swaag.history_deletion_review import (
    compile_reviewed_projected_deletion, compile_reviewed_mixed_deletion,
)
from tests.test_history_deletion_mixed import build, SID, ERASE, KEEP
from tests.test_history_deletion_projection_review import (
    add_meaningful_state, inventory, refresh_events,
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(root):
    # Independently preserve file, directory and symlink identities. Atime
    # is intentionally excluded because a read-only review may update it.
    out = {}
    for p in (root, *sorted(root.rglob("*"))):
        st = p.lstat()
        out[str(p.relative_to(root))] = (
            st.st_mode, st.st_size, st.st_mtime_ns, st.st_ctime_ns,
            st.st_dev, st.st_ino,
            os.readlink(p) if p.is_symlink() else digest(p) if p.is_file() else None,
        )
    return out


def capture(tmp_path, *, later=False):
    root, review, _ = build(tmp_path)
    events = add_meaningful_state(root, review)
    history = HistoryStore(root)
    result = history.archive_session(SID, remove_active=False)
    shard = Path(result["shard_path"])
    catalog = root / "archives/catalog.sqlite3"
    # Exact private offline fixture, not a permission change on owner data.
    catalog.parent.chmod(0o700)
    shard.parent.chmod(0o700)
    catalog.chmod(0o600)
    shard.chmod(0o400)
    assert result["event_count"] == len(events)
    assert history.history_path(SID).is_file()
    decision = ArchiveSourceReview(shard.parent.name, len(events), digest(catalog), digest(shard))
    if later:
        history.rename_session(SID, "a different later session name")
        events = refresh_events(history, review)
        assert len(events) > decision.source_sequence
    return root, review, events, decision, catalog, shard


def compile_archive(root, review, events, decision):
    return compile_reviewed_projected_deletion(
        root, **review, projection_dispositions=inventory(root, events),
        archive_review=decision,
    )


@pytest.mark.parametrize("later", [False, True])
def test_exact_archived_prefix_is_reviewed_without_retiring_original(tmp_path, later):
    root, review, events, decision, catalog, shard = capture(tmp_path, later=later)
    before = snapshot(root)
    candidate, fence, controls, ops = compile_archive(root, review, events, decision)
    assert snapshot(root) == before
    assert len(candidate) == len(events)
    assert {e.sequence for e in candidate if e.event_type == "history_entry_deleted"} == set(fence.canonical.gap_sequences)
    for old, new in zip(events, candidate):
        if new.event_type != "history_entry_deleted":
            assert new.id == old.id and new.payload == old.payload and new.metadata == old.metadata
    dest = tmp_path / "candidate"
    stage_composite_deletion_candidate(dest, candidate, fence,
                                       retained_controls=controls, retained_operations=ops)
    trusted = CompositeDeletionFence.from_payload(json.loads(json.dumps(fence.to_payload())))
    require_composite_deletion_candidate(dest, trusted)
    assert snapshot(root) == before
    assert not (dest / "archives").exists()
    assert ERASE.encode() in shard.read_bytes()
    assert all(ERASE.encode() not in p.read_bytes() for p in dest.rglob("*") if p.is_file())
    manifest = json.dumps(fence.to_payload())
    assert decision.expected_catalog_sha256 not in manifest
    assert decision.expected_shard_sha256 not in manifest
    assert KEEP in json.dumps([e.payload for e in candidate])
    with pytest.raises(HistoryDeletionGapError):
        HistoryStore(dest).rebuild_from_history(SID)


def test_archive_requires_explicit_review_in_new_and_legacy_entrypoints(tmp_path):
    root, review, events, _, _, _ = capture(tmp_path)
    before = snapshot(root)
    with pytest.raises(DeletionCandidateError, match="archive"):
        compile_archive(root, review, events, None)
    with pytest.raises(DeletionCandidateError, match="archive"):
        compile_reviewed_mixed_deletion(root, **review)
    assert snapshot(root) == before


def alter(path, sql, args=()):
    mode = path.stat().st_mode & 0o777
    path.chmod(0o600)
    try:
        with closing(sqlite3.connect(path)) as db:
            with db:
                db.execute(sql, args)
    finally:
        path.chmod(mode)


@pytest.mark.parametrize("damage", [
    "stale_catalog", "stale_shard", "wrong_prefix", "wrong_month", "wrong_name",
    "wrong_count", "outside_path", "foreign_row", "invalid_time", "event_payload",
    "event_metadata", "event_hash", "fts_content", "extra_schema", "trailing_bytes",
    "catalog_sidecar", "shard_sidecar", "extra_file", "extra_month", "missing_shard",
    "hardlink_shard", "symlink_shard", "unprivate_shard",
])
def test_archive_review_refuses_unaccounted_or_inconsistent_source(tmp_path, damage):
    root, review, events, decision, catalog, shard = capture(tmp_path)
    if damage == "stale_catalog":
        decision = replace(decision, expected_catalog_sha256="0"*64)
    elif damage == "stale_shard":
        decision = replace(decision, expected_shard_sha256="1"*64)
    elif damage == "wrong_prefix":
        decision = replace(decision, source_sequence=decision.source_sequence-1)
    elif damage == "wrong_month":
        decision = replace(decision, month="2001-01")
    elif damage in {"wrong_name", "wrong_count", "outside_path", "foreign_row", "invalid_time"}:
        if damage == "wrong_name":
            alter(catalog, "UPDATE archived_sessions SET session_name='unreviewed name'")
        elif damage == "wrong_count":
            alter(catalog, "UPDATE archived_sessions SET event_count=event_count+1")
        elif damage == "outside_path":
            alter(catalog, "UPDATE archived_sessions SET shard_path=?", (str(tmp_path/"outside.sqlite3"),))
        elif damage == "foreign_row":
            alter(catalog, "INSERT INTO archived_sessions VALUES('other_session','foreign','unreviewed',1,'2026-01-01T00:00:00+00:00')")
        else:
            alter(catalog, "UPDATE archived_sessions SET archived_at='not an archive time'")
        decision = replace(decision, expected_catalog_sha256=digest(catalog))
    elif damage in {"event_payload", "event_metadata", "event_hash", "fts_content", "extra_schema"}:
        if damage == "event_payload":
            alter(shard, "UPDATE events SET payload_json='{}' WHERE sequence=2")
        elif damage == "event_metadata":
            alter(shard, "UPDATE events SET metadata_json='{\"unreviewed\":true}' WHERE sequence=2")
        elif damage == "event_hash":
            alter(shard, "UPDATE events SET event_hash=? WHERE sequence=2", ("a"*64,))
        elif damage == "fts_content":
            alter(shard, "UPDATE events_fts SET content='independent unreviewed content' WHERE sequence=2")
        else:
            alter(shard, "CREATE TABLE independent(content TEXT)")
        decision = replace(decision, expected_shard_sha256=digest(shard))
    elif damage == "trailing_bytes":
        shard.chmod(0o600)
        with shard.open("ab") as f:
            f.write(b"unreviewed trailing bytes")
        shard.chmod(0o400)
        decision = replace(decision, expected_shard_sha256=digest(shard))
    elif damage in {"catalog_sidecar", "shard_sidecar"}:
        file = catalog if damage == "catalog_sidecar" else shard
        file.with_name(file.name+"-wal").touch()
    elif damage == "extra_file":
        (shard.parent/"unreviewed.sqlite3").write_bytes(b"synthetic extra copy")
    elif damage == "extra_month":
        (catalog.parent/"2000-01").mkdir()
    elif damage == "missing_shard":
        shard.rename(tmp_path/"retained-shard.sqlite3")
    elif damage == "hardlink_shard":
        os.link(shard, tmp_path/"retained-shard.sqlite3")
    elif damage == "symlink_shard":
        other = tmp_path/"retained-shard.sqlite3"
        shard.rename(other)
        shard.symlink_to(other)
    else:
        shard.chmod(0o444)
    before = snapshot(root)
    with pytest.raises(DeletionCandidateError):
        compile_archive(root, review, events, decision)
    assert snapshot(root) == before
    assert not (tmp_path/"candidate").exists()


def test_archive_unreadable_metadata_never_means_absent(tmp_path, monkeypatch):
    root, review, events, decision, catalog, _ = capture(tmp_path)
    before = snapshot(root)
    original = Path.lstat
    def unavailable(path, *args, **kwargs):
        if path == catalog.parent:
            raise PermissionError("synthetic archive observation unavailable")
        return original(path, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "lstat", unavailable)
        with pytest.raises(CompositeDeletionError):
            compile_archive(root, review, events, decision)
        with pytest.raises(CompositeDeletionError):
            compile_archive(root, review, events, None)
    assert snapshot(root) == before


def test_old_archive_digest_is_not_retained_as_new_canonical_content(tmp_path):
    root, review, events, decision, _, _ = capture(tmp_path)
    history = HistoryStore(root)
    state = history.rebuild_from_history(SID, write_projections=False)
    history.record_event(state, "error", {"operation":"fixture", "error_type":"Fixture",
                        "error":decision.expected_shard_sha256})
    events = refresh_events(history, review)
    before = snapshot(root)
    with pytest.raises(DeletionCandidateError, match="erased|superseded"):
        compile_archive(root, review, events, decision)
    assert snapshot(root) == before
