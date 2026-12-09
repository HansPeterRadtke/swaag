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


# These are the additional ordinary mutable stores rooted in the session
# directory. They are not candidate readers or restore-admission APIs.
_SQLITE_SESSION_STORES = (
    "worker", "orchestration", "delegated", "preemption", "inference",
    "prompt_instruction", "communication",
)


def _mutable_session_store(kind, root, make_config, capacity_resolver=None):
    if kind == "worker":
        from swaag.workers import WorkerStore
        return WorkerStore(root)
    if kind == "orchestration":
        from swaag.orchestration import OrchestrationStore
        return OrchestrationStore(root)
    if kind == "delegated":
        from swaag.delegated_tools import DelegatedToolStore
        return DelegatedToolStore(root)
    if kind == "preemption":
        from swaag.preemption import ModelPreemptionCoordinator
        return ModelPreemptionCoordinator(root)
    if kind == "inference":
        from swaag.inference import InferenceRequestCoordinator
        return InferenceRequestCoordinator(
            root, backend_key="fixture",
            capacity_resolver=capacity_resolver or (lambda: (1, "fixture")),
        )
    if kind == "prompt_instruction":
        from swaag.prompt_instruction_store import PromptInstructionStore
        return PromptInstructionStore(root, make_config(sessions__root=root))
    if kind == "communication":
        from swaag.communication import CommunicationStore
        return CommunicationStore(root)
    if kind == "wakeup":
        from swaag.scheduler import WakeupStore
        return WakeupStore(root)
    if kind == "attachment":
        from swaag.attachments import AttachmentStore
        return AttachmentStore(root, max_upload_bytes=1024)
    raise AssertionError(kind)


@pytest.mark.parametrize("kind", [*_SQLITE_SESSION_STORES, "wakeup", "attachment"])
@pytest.mark.parametrize("composite", [False, True])
def test_mutable_session_store_constructor_refuses_candidate(tmp_path, make_config, kind, composite):
    root, _, fence = staged(tmp_path, composite)
    before = snapshot(root)
    with pytest.raises(RuntimeError, match="quarantined"):
        _mutable_session_store(kind, root, make_config)
    assert snapshot(root) == before
    if composite:
        from swaag.history_deletion_admission import require_composite_deletion_candidate
        require_composite_deletion_candidate(root, fence)


@pytest.mark.parametrize("kind", _SQLITE_SESSION_STORES)
def test_mutable_session_store_deferred_open_and_latched_refusal(tmp_path, make_config, kind):
    candidate, _, _ = staged(tmp_path, False)
    root = tmp_path / "ordinary"
    store = _mutable_session_store(kind, root, make_config)
    with store._connect() as db:
        assert db.execute("SELECT 1").fetchone()[0] == 1
    deferred = store._connect()
    marker = root / DELETION_CANDIDATE_MANIFEST
    marker.write_bytes((candidate / marker.name).read_bytes())
    before = snapshot(root)
    with pytest.raises(RuntimeError, match="quarantined"):
        with deferred:
            pytest.fail("A deferred writable database connection was entered")
    assert snapshot(root) == before
    marker.unlink()
    before = snapshot(root)
    with pytest.raises(RuntimeError, match="quarantined"):
        store._connect()
    assert snapshot(root) == before


def test_inference_quarantine_refuses_before_capacity_probe(tmp_path, make_config):
    from unittest.mock import Mock
    root = tmp_path / "ordinary"
    probe = Mock(return_value=(1, "fixture"))
    store = _mutable_session_store("inference", root, make_config, probe)
    marker = root / DELETION_CANDIDATE_MANIFEST
    marker.write_text("invalid candidate still means quarantine")
    before = snapshot(root)
    with pytest.raises(RuntimeError, match="quarantined"):
        store.acquire("request_not_needed")
    probe.assert_not_called()
    assert snapshot(root) == before


def test_wakeup_deferred_lock_and_save_stay_fenced(tmp_path, make_config):
    root = tmp_path / "ordinary"
    store = _mutable_session_store("wakeup", root, make_config)
    assert store.list_all() == []
    deferred = store._locked()
    marker = root / DELETION_CANDIDATE_MANIFEST
    marker.write_text("fixture")
    before = snapshot(root)
    with pytest.raises(RuntimeError, match="quarantined"):
        with deferred:
            pytest.fail("A deferred wakeup lock was entered")
    assert snapshot(root) == before
    marker.unlink()
    before = snapshot(root)
    with pytest.raises(RuntimeError, match="quarantined"):
        store.list_all()
    with pytest.raises(RuntimeError, match="quarantined"):
        store._save_unlocked([])
    assert snapshot(root) == before


def test_attachment_reads_and_writes_stay_fenced(tmp_path, make_config):
    root = tmp_path / "ordinary"
    store = _mutable_session_store("attachment", root, make_config)
    ref = store.add_bytes(b"fixture bytes", original_name="fixture.txt")
    assert store.read_bytes(ref) == b"fixture bytes"
    marker = root / DELETION_CANDIDATE_MANIFEST
    marker.write_text("fixture")
    before = snapshot(root)
    with pytest.raises(RuntimeError, match="quarantined"):
        store.path_for(ref)
    marker.unlink()
    before = snapshot(root)
    with pytest.raises(RuntimeError, match="quarantined"):
        store.read_bytes(ref)
    with pytest.raises(RuntimeError, match="quarantined"):
        store.add_bytes(b"other fixture", original_name="other.txt")
    assert snapshot(root) == before


@pytest.mark.parametrize("injected", [False, True])
def test_runtime_candidate_refuses_before_model_factory(tmp_path, make_config, monkeypatch, injected):
    from unittest.mock import Mock
    from swaag.history import HistoryStore
    from swaag.runtime import AgentRuntime
    root, _, _ = staged(tmp_path, False)
    config_root = tmp_path / "ordinary" if injected else root
    cfg = make_config(sessions__root=config_root)
    history = HistoryStore(root) if injected else None
    factory = Mock(side_effect=AssertionError("Model factory must not be entered"))
    monkeypatch.setattr("swaag.runtime.build_model_client", factory)
    before = snapshot(root)
    with pytest.raises(RuntimeError, match="quarantined|read-only"):
        AgentRuntime(cfg, history_store=history)
    factory.assert_not_called()
    assert snapshot(root) == before
    if injected:
        assert not config_root.exists()


@pytest.mark.parametrize("kind", ["execution", "worker"])
def test_direct_lock_refuses_candidate_without_creating_lock(tmp_path, kind):
    from swaag.history import HistoryStore
    from swaag.session_lock import session_execution_lock, worker_lifecycle_lock
    root, _, fence = staged(tmp_path, False)
    history = HistoryStore(root)
    if kind == "execution":
        deferred = session_execution_lock(history, fence.canonical.session_id)
    else:
        deferred = worker_lifecycle_lock(root, "worker_fixture")
    before = snapshot(root)
    with pytest.raises(RuntimeError, match="quarantined|read-only"):
        with deferred:
            pytest.fail("A quarantined lock was entered")
    assert snapshot(root) == before


def test_mutable_store_refuses_dangling_marker(tmp_path, make_config):
    root = tmp_path / "ordinary"
    root.mkdir()
    marker = root / DELETION_CANDIDATE_MANIFEST
    marker.symlink_to(tmp_path / "absent")
    before = sorted(p.name for p in root.iterdir())
    with pytest.raises(RuntimeError, match="quarantined"):
        _mutable_session_store("worker", root, make_config)
    assert sorted(p.name for p in root.iterdir()) == before
    assert marker.is_symlink()
