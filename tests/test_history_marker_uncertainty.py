"""Cooperating derivative-store boundaries on marker lookup failure.

Fault injection is limited to metadata for the exact synthetic marker.
All database constructors, connections, and provider calls are real store
paths; no external service or owner history is involved.
"""
import os
from pathlib import Path
import pytest

from swaag.events import DELETION_CANDIDATE_MANIFEST
from swaag.history_archive import HistoryArchiveStore
from swaag.embedding_index import DerivedEmbeddingIndex
from swaag.orchestrator_operations import OrchestratorOperations
from tests.test_history_deletion_readonly import snapshot
from tests.test_history_deletion_derivative_guards import NoProvider


def factory(kind, root, provider):
    if kind == "archive":
        return HistoryArchiveStore(root)
    if kind == "embedding":
        return DerivedEmbeddingIndex(root, provider)
    return OrchestratorOperations(root)


def observe(kind, store):
    if kind == "archive":
        return store.list_entries()
    if kind == "embedding":
        return store.search("synthetic permitted fixture")
    with store.connect() as db:
        return db.execute("SELECT COUNT(*) FROM operations").fetchone()[0]


def deferred(kind, store):
    if kind == "archive":
        return store._catalog()
    if kind == "embedding":
        return store._connect()
    return store.connect()


def inaccessible(patch, marker):
    def failing_lookup(original):
        def fail(path, *args, **kwargs):
            if not isinstance(path, int) and Path(os.fsdecode(path)) == marker:
                raise PermissionError("synthetic marker lookup is inaccessible")
            return original(path, *args, **kwargs)
        return fail
    # os.path.lexists uses os.lstat, while Path.lstat on Python 3.12
    # delegates to os.stat(follow_symlinks=False). Reproduce the same
    # unavailable filesystem observation for both public APIs.
    patch.setattr(os, "lstat", failing_lookup(os.lstat))
    patch.setattr(os, "stat", failing_lookup(os.stat))


@pytest.mark.parametrize("kind", ["archive", "embedding", "operation"])
def test_constructor_refuses_uncertain_marker_without_initializing_store(tmp_path, monkeypatch, kind):
    root = tmp_path / "ordinary"
    root.mkdir()
    provider = NoProvider()
    before = snapshot(root)
    with monkeypatch.context() as patch:
        inaccessible(patch, root / DELETION_CANDIDATE_MANIFEST)
        with pytest.raises(RuntimeError, match="quarantined"):
            factory(kind, root, provider)
    assert snapshot(root) == before
    assert provider.calls == []


@pytest.mark.parametrize("kind", ["archive", "embedding", "operation"])
def test_deferred_connection_refuses_uncertain_marker_and_stays_fenced(tmp_path, monkeypatch, kind):
    root = tmp_path / "ordinary"
    provider = NoProvider()
    store = factory(kind, root, provider)
    connection = deferred(kind, store)
    before = snapshot(root)
    with monkeypatch.context() as patch:
        inaccessible(patch, root / DELETION_CANDIDATE_MANIFEST)
        with pytest.raises(RuntimeError, match="quarantined"):
            with connection:
                pytest.fail("opened mutable SQLite after unverified marker lookup")
    assert snapshot(root) == before
    with pytest.raises(RuntimeError, match="quarantined"):
        observe(kind, store)
    assert provider.calls == []
    assert snapshot(root) == before


@pytest.mark.parametrize("kind", ["archive", "embedding", "operation"])
def test_direct_observation_refuses_uncertain_marker_without_payload_or_provider(tmp_path, monkeypatch, kind):
    root = tmp_path / "ordinary"
    provider = NoProvider()
    store = factory(kind, root, provider)
    before = snapshot(root)
    with monkeypatch.context() as patch:
        inaccessible(patch, root / DELETION_CANDIDATE_MANIFEST)
        with pytest.raises(RuntimeError, match="quarantined"):
            observe(kind, store)
    assert provider.calls == []
    assert snapshot(root) == before
    with pytest.raises(RuntimeError, match="quarantined"):
        observe(kind, store)
    assert provider.calls == []
    assert snapshot(root) == before
