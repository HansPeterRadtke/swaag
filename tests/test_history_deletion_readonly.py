"""Candidate readers must never write even a derivative or SQLite header."""
import pytest

from swaag.history import HistoryStore, HistoryDeletionGapError
from swaag.history_deletion_candidate import (
    stage_canonical_deletion_candidate, DELETION_CANDIDATE_MANIFEST,
)
from swaag.history_deletion_admission import (
    stage_composite_deletion_candidate, require_composite_deletion_candidate,
)
from tests.test_history_deletion_mixed import build, compile_mixed, tree, SID, KEEP, ERASE


def snapshot(root):
    return tree(root), {
        str(p.relative_to(root)): (p.stat().st_mode, p.stat().st_size,
                                   p.stat().st_mtime_ns, p.stat().st_ctime_ns)
        for p in (root, *root.rglob("*"))
    }


def staged(tmp_path, composite):
    original, review, _ = build(tmp_path)
    events, fence, controls, ops = compile_mixed(original, review)
    root = tmp_path / "candidate"
    if composite:
        stage_composite_deletion_candidate(root, events, fence,
                                           retained_controls=controls,
                                           retained_operations=ops)
    else:
        stage_canonical_deletion_candidate(root, events, fence.canonical)
    return root, events, fence


@pytest.mark.parametrize("composite", [False, True])
def test_candidate_constructor_is_readonly(tmp_path, composite):
    root, _, fence = staged(tmp_path, composite)
    before = snapshot(root)
    reader = HistoryStore(root)
    assert reader.is_deletion_candidate()
    with pytest.raises(HistoryDeletionGapError):
        reader.rebuild_from_history(SID)
    assert snapshot(root) == before
    if composite:
        require_composite_deletion_candidate(root, fence)


@pytest.mark.parametrize("composite", [False, True])
def test_candidate_public_reads_never_write(tmp_path, composite):
    root, events, fence = staged(tmp_path, composite)
    before = snapshot(root)
    reader = HistoryStore(root)
    assert reader.list_sessions() == [SID]
    assert reader.list_archived_sessions() == []
    assert reader.read_history(SID) == list(events)
    assert list(reader.iter_history_reverse(SID)) == list(reversed(events))
    assert reader.read_history_window(SID, start_sequence=2, limit=3) == list(events[1:4])
    page, following = reader.read_history_event_page(
        SID, start_sequence=1, limit=len(events), event_types=["message_added"])
    assert page == [e for e in events if e.event_type == "message_added"]
    assert following == len(events) + 1
    assert reader.has_history_at_or_after(SID, len(events))
    assert not reader.has_history_at_or_after(SID, len(events)+1)
    result = reader.query_history_details(SID, KEEP)
    assert result["search_backend"] == "exact_replay"
    assert KEEP in repr(result["matches"])
    assert ERASE not in repr(reader.query_history_details(SID, ERASE)["matches"])
    assert snapshot(root) == before
    if composite:
        require_composite_deletion_candidate(root, fence)


def test_open_candidate_cannot_become_writable_when_marker_disappears(tmp_path):
    root, _, _ = staged(tmp_path, False)
    reader = HistoryStore(root)
    (root / DELETION_CANDIDATE_MANIFEST).unlink()
    before = snapshot(root)
    with pytest.raises(HistoryDeletionGapError):
        reader._sqlite_connect()
    with pytest.raises(HistoryDeletionGapError):
        reader.read_history(SID)
    assert snapshot(root) == before
