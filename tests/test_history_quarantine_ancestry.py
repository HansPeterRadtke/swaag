"""Private actual interrupted restore and descendant store admission fixtures."""
import json
from pathlib import Path

import pytest

from swaag.events import DELETION_CANDIDATE_MANIFEST
from swaag.history import HistoryStore, HistoryDeletionGapError
from swaag.history_deletion_candidate import DeletionCandidateError
from swaag.history_quarantine import DeletionCandidateGuard, deletion_candidate_observed
from swaag.workers import WorkerStore
from swaag.attachments import AttachmentStore
from swaag.history_deletion_backups import stage_integrated_backup_restore
from tests.test_history_deletion_backups import backup_set
from tests.test_history_deletion_execution import snapshot


@pytest.mark.parametrize("child", ["history", "execution"])
def test_interrupted_restore_before_child_marker_is_still_quarantined(
        tmp_path, backup_set, monkeypatch, child):
    from swaag import history_deletion_backups as module
    original, original_before, _, root, expected, _ = backup_set
    before = snapshot(root)
    dest = tmp_path / "restored"
    marker = dest / child / DELETION_CANDIDATE_MANIFEST
    write = module._write_new
    def interrupted(path, chunks):
        if path == marker:
            raise OSError("controlled interruption before child marker")
        return write(path, chunks)
    monkeypatch.setattr(module, "_write_new", interrupted)
    with pytest.raises(DeletionCandidateError):
        stage_integrated_backup_restore(root, "cold", dest, expected)
    assert (dest / DELETION_CANDIDATE_MANIFEST).is_file()
    target = dest / child
    assert target.is_dir() and not marker.exists() and not list(target.iterdir())
    partial = snapshot(dest)
    reader = HistoryStore(target)
    assert reader.is_deletion_candidate()
    with pytest.raises(HistoryDeletionGapError):
        reader.list_session_entries()
    with pytest.raises(RuntimeError, match="quarantined"):
        WorkerStore(target)
    with pytest.raises(RuntimeError, match="quarantined"):
        AttachmentStore(target, max_upload_bytes=1000)
    assert snapshot(dest) == partial
    assert snapshot(root) == before and snapshot(original) == original_before


def test_nested_and_nonexistent_descendants_refuse_ordinary_creation(tmp_path):
    outer = tmp_path / "partial"
    outer.mkdir()
    (outer / DELETION_CANDIDATE_MANIFEST).write_text("{}")
    nested = outer / "child" / "new"
    before = snapshot(outer)
    assert deletion_candidate_observed(nested)
    reader = HistoryStore(nested)
    assert reader.is_deletion_candidate()
    with pytest.raises(HistoryDeletionGapError):
        reader.list_session_entries()
    with pytest.raises(RuntimeError, match="quarantined"):
        WorkerStore(nested)
    assert not nested.exists() and snapshot(outer) == before


def test_alias_to_unmarked_descendant_is_refused(tmp_path):
    outer = tmp_path / "partial"
    outer.mkdir()
    (outer / DELETION_CANDIDATE_MANIFEST).write_text("{}")
    child = outer / "child"
    child.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(child, target_is_directory=True)
    before = snapshot(outer)
    assert deletion_candidate_observed(alias)
    with pytest.raises(RuntimeError, match="quarantined"):
        WorkerStore(alias)
    assert snapshot(outer) == before


def test_alias_inside_quarantine_cannot_be_used_as_ordinary_root(tmp_path):
    outer = tmp_path / "partial"
    outer.mkdir()
    (outer / DELETION_CANDIDATE_MANIFEST).write_text("{}")
    ordinary = tmp_path / "ordinary"
    ordinary.mkdir()
    alias = outer / "alias"
    alias.symlink_to(ordinary, target_is_directory=True)
    before = snapshot(ordinary)
    assert deletion_candidate_observed(alias)
    with pytest.raises(RuntimeError, match="quarantined"):
        WorkerStore(alias)
    assert snapshot(ordinary) == before


def test_existing_guard_remains_closed_after_ancestor_marker_disappears(tmp_path):
    outer = tmp_path / "ordinary"
    child = outer / "child"
    child.mkdir(parents=True)
    guard = DeletionCandidateGuard(child)
    guard.require()
    marker = outer / DELETION_CANDIDATE_MANIFEST
    marker.write_text("{}")
    with pytest.raises(RuntimeError, match="quarantined"):
        guard.require()
    marker.unlink()
    with pytest.raises(RuntimeError, match="quarantined"):
        guard.require()


def test_inaccessible_ancestor_marker_is_not_absence(tmp_path, monkeypatch):
    outer = tmp_path / "ordinary"
    child = outer / "child"
    child.mkdir(parents=True)
    marker = outer / DELETION_CANDIDATE_MANIFEST
    original = Path.lstat
    def inaccessible(path, *args, **kwargs):
        if path == marker:
            raise PermissionError("controlled ancestor access failure")
        return original(path, *args, **kwargs)
    before = snapshot(child)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "lstat", inaccessible)
        with pytest.raises(RuntimeError, match="quarantined"):
            WorkerStore(child)
    assert snapshot(child) == before


def test_unmarked_ordinary_sibling_still_works(tmp_path):
    outer = tmp_path / "partial"
    outer.mkdir()
    (outer / DELETION_CANDIDATE_MANIFEST).write_text("{}")
    ordinary = tmp_path / "ordinary"
    assert not deletion_candidate_observed(ordinary)
    history = HistoryStore(ordinary)
    state = history.create(config_fingerprint="fixture", model_base_url="fixture")
    assert history.read_history(state.session_id)[0].session_id == state.session_id
