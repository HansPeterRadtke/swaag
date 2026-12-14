"""Bounded current backup inventory and actual quarantined restoration fixtures."""
import json
import shutil
from pathlib import Path

import pytest

from swaag.events import DELETION_CANDIDATE_MANIFEST
from swaag.history import HistoryStore, HistoryDeletionGapError
from swaag.history_deletion_candidate import DeletionCandidateError
from swaag.history_deletion_backups import (
    IntegratedBackupSetFence, require_integrated_backup_set,
    stage_integrated_backup_restore,
)
from swaag.history_deletion_bundle import (
    compile_reviewed_integrated_deletion, require_integrated_deletion_candidate,
    stage_integrated_deletion_candidate,
)
from swaag.workers import WorkerStore
from tests.test_history_deletion_bundle import build, stage
from tests.test_history_deletion_execution import snapshot
from tests.test_history_deletion_mixed import SID, ERASE, KEEP


@pytest.fixture
def backup_set(tmp_path):
    original, review, _ = build(tmp_path)
    original_before = snapshot(original)
    current, fence, events, *_ = stage(tmp_path, original, review)
    root = tmp_path / "backups"
    root.mkdir(mode=0o700)
    for name in ("local", "cold"):
        shutil.copytree(current, root / name)
    expected = IntegratedBackupSetFence(fence, ("local", "cold"))
    return original, original_before, review, root, expected, events


def test_exact_reviewed_set_and_real_quarantined_restore(tmp_path, backup_set):
    original, original_before, _, root, expected, events = backup_set
    before = snapshot(root)
    trusted = IntegratedBackupSetFence.from_payload(json.loads(json.dumps(expected.to_payload())))
    assert trusted == expected and trusted.copy_ids == ("cold", "local")
    require_integrated_backup_set(root, trusted)
    dest = tmp_path / "restored"
    stage_integrated_backup_restore(root, "cold", dest, trusted)
    require_integrated_deletion_candidate(dest, expected.current)
    # Verify actual byte-identical complete copies, not a result flag.
    files = lambda base: {p.relative_to(base).as_posix():p.read_bytes()
                          for p in base.rglob("*") if p.is_file()}
    assert files(dest) == files(root / "cold")
    assert all(ERASE.encode() not in data for data in files(dest).values())
    reader = HistoryStore(dest / "history")
    assert reader.read_history(SID) == list(events)
    assert KEEP in json.dumps(reader.query_history_details(SID, KEEP)["matches"])
    with pytest.raises(HistoryDeletionGapError):
        reader.rebuild_from_history(SID)
    for child in (dest, dest / "history", dest / "execution"):
        with pytest.raises(RuntimeError, match="quarantined"):
            WorkerStore(child)
    assert snapshot(root) == before and snapshot(original) == original_before


def test_older_valid_generation_cannot_be_used_or_ignored(tmp_path, backup_set):
    original, original_before, review, root, expected, _ = backup_set
    # An independently valid previous generation is not current authority.
    older = dict(review, deletion_id="deletion_" + "7b" * 16)
    events, composite, controls, ops, projection, execution = compile_reviewed_integrated_deletion(
        original, **older)
    stale = tmp_path / "stale"
    old = stage_integrated_deletion_candidate(stale, events, composite, projection, execution,
                                             retained_controls=controls, retained_operations=ops)
    require_integrated_deletion_candidate(stale, old)
    assert old != expected.current
    (root / "cold").rename(tmp_path / "preserved-current")
    stale.rename(root / "cold")
    # The previously existing single-copy verifier alone would accept local.
    require_integrated_deletion_candidate(root / "local", expected.current)
    before = snapshot(root)
    with pytest.raises(DeletionCandidateError):
        require_integrated_backup_set(root, expected)
    dest = tmp_path / "restored"
    with pytest.raises(DeletionCandidateError):
        stage_integrated_backup_restore(root, "local", dest, expected)
    assert not dest.exists()
    assert snapshot(root) == before and snapshot(original) == original_before


@pytest.mark.parametrize("damage", ["missing", "extra", "old_original", "mixed", "linked", "hardlinked"])
def test_backup_inventory_refuses_unsupported_copies(tmp_path, backup_set, damage):
    original, original_before, _, root, expected, _ = backup_set
    cold = root / "cold"
    if damage == "missing":
        cold.rename(tmp_path / "preserved")
    elif damage == "extra":
        (root / "unreviewed").write_bytes(b"unreviewed backup fixture")
    elif damage == "old_original":
        cold.rename(tmp_path / "preserved")
        shutil.copytree(original, cold)
    elif damage == "mixed":
        file = cold / "history" / "history.sqlite3"
        shutil.copyfile(original / "history.sqlite3", file)
    elif damage == "linked":
        cold.rename(tmp_path / "preserved")
        cold.symlink_to(tmp_path / "preserved", target_is_directory=True)
    else:
        import os
        file = cold / "history" / "history.sqlite3"
        file.rename(tmp_path / "preserved.sqlite3")
        os.link(root / "local" / "history" / "history.sqlite3", file)
    dest = tmp_path / "restored"
    with pytest.raises(DeletionCandidateError):
        require_integrated_backup_set(root, expected)
    with pytest.raises(DeletionCandidateError):
        stage_integrated_backup_restore(root, "local", dest, expected)
    assert not dest.exists() and snapshot(original) == original_before


def test_mutation_of_earlier_copy_during_later_verification_refused(tmp_path, backup_set, monkeypatch):
    from swaag import history_deletion_backups as module
    _, _, _, root, expected, _ = backup_set
    verify = module.require_integrated_deletion_candidate
    def changed(path, fence):
        verify(path, fence)
        if path.name == "local":
            (root / "cold" / "unreviewed").write_text("new independent fixture")
    monkeypatch.setattr(module, "require_integrated_deletion_candidate", changed)
    dest = tmp_path / "restored"
    with pytest.raises(DeletionCandidateError):
        stage_integrated_backup_restore(root, "local", dest, expected)
    assert not dest.exists()
    assert (root / "cold" / "unreviewed").read_text() == "new independent fixture"


def test_interrupted_restore_is_quarantined_and_never_overwritten(tmp_path, backup_set, monkeypatch):
    from swaag import history_deletion_backups as module
    original, original_before, _, root, expected, _ = backup_set
    before = snapshot(root)
    dest = tmp_path / "restored"
    calls = []
    def interrupted(source, target, stamp):
        calls.append(source)
        # No payload is copied before every mutable-store root is fenced.
        for child in (dest, dest / "history", dest / "execution"):
            assert (child / DELETION_CANDIDATE_MANIFEST).is_file()
        raise OSError("controlled copy failure")
    monkeypatch.setattr(module, "_copy_reviewed_file", interrupted)
    with pytest.raises(DeletionCandidateError):
        stage_integrated_backup_restore(root, "cold", dest, expected)
    assert len(calls) == 1
    partial = snapshot(dest)
    for child in (dest, dest / "history", dest / "execution"):
        with pytest.raises(RuntimeError, match="quarantined"):
            WorkerStore(child)
    with pytest.raises(DeletionCandidateError):
        require_integrated_deletion_candidate(dest, expected.current)
    with pytest.raises(FileExistsError):
        stage_integrated_backup_restore(root, "cold", dest, expected)
    assert len(calls) == 1
    assert snapshot(dest) == partial and snapshot(root) == before
    assert snapshot(original) == original_before


def test_unreviewed_copy_and_indirect_or_nested_destination_refused(tmp_path, backup_set):
    _, _, _, root, expected, _ = backup_set
    dest = tmp_path / "restored"
    with pytest.raises(DeletionCandidateError):
        stage_integrated_backup_restore(root, "unknown", dest, expected)
    with pytest.raises(ValueError):
        stage_integrated_backup_restore(root, "../local", dest, expected)
    with pytest.raises(DeletionCandidateError):
        stage_integrated_backup_restore(root, "local", root / "restored", expected)
    link = tmp_path / "indirect"
    link.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(DeletionCandidateError):
        stage_integrated_backup_restore(root, "local", link / "restored", expected)
    assert not dest.exists() and not (root / "restored").exists()


@pytest.mark.parametrize("ids", [(), ("local", "local"), ("../outside",), ("x/y",), ("x",) * 17, [ "local" ]])
def test_invalid_backup_inventory_rejected(backup_set, ids):
    _, _, _, _, expected, _ = backup_set
    with pytest.raises(ValueError):
        IntegratedBackupSetFence(expected.current, ids)
