"""Known direct derivative APIs must not mutate quarantined storage or dispatch."""
import pytest

from swaag.events import DELETION_CANDIDATE_MANIFEST
from swaag.history_archive import HistoryArchiveStore
from swaag.embedding_index import DerivedEmbeddingIndex
from swaag.orchestrator_operations import OrchestratorOperations
from tests.test_history_deletion_readonly import staged, snapshot


def test_direct_archive_constructor_never_creates_candidate_catalog(tmp_path):
    root, _, _ = staged(tmp_path, True)
    before = snapshot(root)
    with pytest.raises(RuntimeError, match="quarantined"):
        HistoryArchiveStore(root)
    assert snapshot(root) == before


def test_already_open_archive_refuses_marker_before_any_new_shard(tmp_path):
    root, events, _ = staged(tmp_path, False)
    ordinary = tmp_path / "ordinary"
    archive = HistoryArchiveStore(ordinary)
    marker = ordinary / DELETION_CANDIDATE_MANIFEST
    marker.write_bytes((root / marker.name).read_bytes())
    before = snapshot(ordinary)
    # Use only an independently retained non-gap event. Rejection must be
    # because the destination is quarantined, not because the input has gaps.
    with pytest.raises(RuntimeError, match="quarantined"):
        archive.archive_events("other_session", "retained", [events[-1]])
    assert snapshot(ordinary) == before
    marker.unlink()
    after_marker_removal = snapshot(ordinary)
    with pytest.raises(RuntimeError, match="quarantined"):
        archive.list_entries()
    assert snapshot(ordinary) == after_marker_removal


class NoProvider:
    def __init__(self):
        self.calls = []
    def embed(self, texts):
        self.calls.append(tuple(texts))
        return [[1.0, 0.0] for _ in texts]


def test_open_embedding_reader_refuses_before_provider_and_stays_fenced(tmp_path):
    root, _, _ = staged(tmp_path, False)
    ordinary = tmp_path / "ordinary"
    provider = NoProvider()
    index = DerivedEmbeddingIndex(ordinary, provider)
    marker = ordinary / DELETION_CANDIDATE_MANIFEST
    marker.write_bytes((root / marker.name).read_bytes())
    before = snapshot(ordinary)
    with pytest.raises(RuntimeError, match="quarantined"):
        index.search("fixture query")
    assert provider.calls == []
    assert snapshot(ordinary) == before
    marker.unlink()
    before = snapshot(ordinary)
    with pytest.raises(RuntimeError, match="quarantined"):
        index.upsert("other_session", 1, "reason", "fixture text")
    assert provider.calls == []
    assert snapshot(ordinary) == before


def test_open_operation_ledger_remains_fenced_after_observed_marker(tmp_path):
    root, _, _ = staged(tmp_path, False)
    ordinary = tmp_path / "ordinary"
    ledger = OrchestratorOperations(ordinary)
    marker = ordinary / DELETION_CANDIDATE_MANIFEST
    marker.write_bytes((root / marker.name).read_bytes())
    before = snapshot(ordinary)
    with pytest.raises(RuntimeError, match="quarantined"):
        with ledger.connect():
            pass
    assert snapshot(ordinary) == before
    marker.unlink()
    before = snapshot(ordinary)
    with pytest.raises(RuntimeError, match="quarantined"):
        with ledger.connect():
            pass
    assert snapshot(ordinary) == before


@pytest.mark.parametrize("kind", ["history", "archive", "embedding", "operation"])
def test_deferred_connection_checks_marker_at_actual_open(tmp_path, kind):
    """Obtaining a context manager before quarantine must not grant later I/O."""
    from swaag.history import HistoryStore
    root, _, _ = staged(tmp_path, False)
    ordinary = tmp_path / "ordinary"
    if kind == "history":
        store = HistoryStore(ordinary)
        connect = store._sqlite_connect
    elif kind == "archive":
        store = HistoryArchiveStore(ordinary)
        connect = store._catalog
    elif kind == "embedding":
        store = DerivedEmbeddingIndex(ordinary, NoProvider())
        connect = store._connect
    else:
        store = OrchestratorOperations(ordinary)
        connect = store.connect
    deferred = connect()
    marker = ordinary / DELETION_CANDIDATE_MANIFEST
    marker.write_bytes((root / marker.name).read_bytes())
    before = snapshot(ordinary)
    with pytest.raises(RuntimeError, match="quarantined|read-only"):
        with deferred:
            pytest.fail("A deferred writable database connection was entered")
    assert snapshot(ordinary) == before
    marker.unlink()
    before = snapshot(ordinary)
    with pytest.raises(RuntimeError, match="quarantined|read-only"):
        connect()
    assert snapshot(ordinary) == before
