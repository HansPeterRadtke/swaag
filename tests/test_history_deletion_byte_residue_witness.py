"""Reproduce the difference between logical integrity and exact fresh bytes."""
from contextlib import closing
import sqlite3

from swaag.history_deletion_admission import require_composite_deletion_candidate
from tests.test_history_deletion_admission import staged, digest_tree
from tests.test_history_deletion_candidate import ERASE


def inject_unused_page_residue(path):
    # A disposable database only. Restore its exact logical schema and rows
    # after temporarily allocating pages containing a synthetic retired marker.
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA secure_delete=OFF")
        db.execute("CREATE TABLE disposable_spill(payload TEXT)")
        db.executemany("INSERT INTO disposable_spill VALUES (?)",
                       [(ERASE * 100,) for _ in range(32)])
        db.commit()
        db.execute("DROP TABLE disposable_spill")
        db.commit()
        assert db.execute("PRAGMA freelist_count").fetchone()[0] > 0
    assert ERASE.encode() in path.read_bytes()


def test_logically_equal_candidate_can_contain_unused_page_residue(tmp_path):
    fixture, _, fence, root = staged(tmp_path)
    original_before = digest_tree(fixture[0].root)
    file = root / "history.sqlite3"
    assert ERASE.encode() not in file.read_bytes()
    inject_unused_page_residue(file)
    before = digest_tree(root)
    # This is the precise LIMITATION of the existing logical verifier, not
    # acceptance of the damaged bytes as a clean deletion/restore result.
    require_composite_deletion_candidate(root, fence)
    assert ERASE.encode() in file.read_bytes()
    assert digest_tree(root) == before
    assert digest_tree(fixture[0].root) == original_before
