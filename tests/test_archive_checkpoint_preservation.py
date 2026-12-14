"""Private fixtures: active archival cannot discard independent recovery files."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading

import pytest

from swaag.history import HistoryStore, HistoryInvariantError
from swaag.runtime import AgentRuntime
from swaag.session_lock import session_execution_lock


def make_runtime(make_config, tmp_path):
    cfg = make_config()
    cfg.embedding_index.enabled = False
    root = tmp_path / "workspace"
    root.mkdir()
    target = root / "example.txt"
    target.write_bytes(b"original workspace contents\n")
    cfg.tools.read_roots = [root]
    runtime = AgentRuntime(cfg, model_client=object())
    state = runtime.create_or_load_session()
    return runtime, state, root, target


def contents(path):
    return {str(p.relative_to(path)): p.read_bytes()
            for p in path.rglob("*") if p.is_file() and not p.is_symlink()}


def test_checkpoint_preserved_and_still_restorable(make_config, tmp_path):
    runtime, state, root, target = make_runtime(make_config, tmp_path)
    history = runtime.history
    sid = state.session_id
    checkpoint = runtime.create_code_checkpoint(state, workspace_root=str(root))
    target.write_bytes(b"later workspace contents\n")
    with session_execution_lock(history, sid):
        pass
    active = history.history_path(sid).parent
    original = contents(active)
    with pytest.raises(HistoryInvariantError, match="checkpoint"):
        history.archive_session(sid, remove_active=True)
    assert contents(active) == original
    assert target.read_bytes() == b"later workspace contents\n"
    runtime.restore_code_checkpoint(state, checkpoint_ref=checkpoint["checkpoint_id"],
                                    workspace_root=str(root))
    assert target.read_bytes() == b"original workspace contents\n"


@pytest.mark.parametrize("kind", ["interrupted_checkpoint", "unrecognized_file", "unrecognized_directory", "unexpected_control_child"])
def test_unverified_independent_files_preserved(tmp_path, kind):
    history = HistoryStore(tmp_path / "sessions")
    state = history.create(config_fingerprint="fixture", model_base_url="fixture")
    sid = state.session_id
    active = history.history_path(sid).parent
    if kind == "interrupted_checkpoint":
        path = history.code_checkpoints_dir(sid) / "unfinished" / "files" / "original.txt"
    elif kind == "unrecognized_directory":
        path = active / "unrecognized" / "original.txt"
    elif kind == "unexpected_control_child":
        path = history.control_inbox_dir(sid) / "unfinished" / "original.txt"
    else:
        path = active / "unrecognized.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"uncommitted independent fixture")
    with session_execution_lock(history, sid):
        pass
    before = contents(active)
    with pytest.raises(HistoryInvariantError, match="checkpoint|unsupported"):
        history.archive_session(sid, remove_active=True)
    assert contents(active) == before
    assert history.read_history(sid)


def test_empty_checkpoint_directory_does_not_prevent_normal_archive(tmp_path):
    history = HistoryStore(tmp_path / "sessions")
    state = history.create(config_fingerprint="fixture", model_base_url="fixture")
    sid = state.session_id
    history.code_checkpoints_dir(sid).mkdir()
    original = history.read_history(sid)
    history.archive_session(sid, remove_active=True)
    assert not history.history_path(sid).parent.exists()
    assert history.read_history(sid) == original


def test_checkpoint_creation_owns_session_until_snapshot_committed(make_config, tmp_path, monkeypatch):
    from swaag import runtime as runtime_module
    runtime, state, root, target = make_runtime(make_config, tmp_path)
    history = runtime.history
    peer = HistoryStore(history.root)
    original_snapshot = runtime_module.snapshot_tree
    entered, release = threading.Event(), threading.Event()

    def hold_snapshot(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original_snapshot(*args, **kwargs)

    monkeypatch.setattr(runtime_module, "snapshot_tree", hold_snapshot)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(runtime.create_code_checkpoint, state, workspace_root=str(root))
        try:
            assert entered.wait(5)
            with pytest.raises(RuntimeError, match="owned"):
                peer.archive_session(state.session_id, remove_active=True)
        finally:
            release.set()
        checkpoint = future.result(timeout=5)
    assert Path(checkpoint["storage_path"], "files", target.name).read_bytes() == target.read_bytes()
    assert history.history_path(state.session_id).is_file()


def test_recorded_checkpoint_missing_storage_still_refuses_retirement(make_config, tmp_path):
    runtime, state, root, target = make_runtime(make_config, tmp_path)
    history = runtime.history
    sid = state.session_id
    checkpoint = runtime.create_code_checkpoint(state, workspace_root=str(root))
    saved = tmp_path / "retained-original"
    Path(checkpoint["storage_path"]).rename(saved)
    original = contents(history.history_path(sid).parent)
    with pytest.raises(HistoryInvariantError, match="checkpoint"):
        history.archive_session(sid, remove_active=True)
    assert contents(history.history_path(sid).parent) == original
    assert (saved / "files" / target.name).read_bytes() == target.read_bytes()


def test_linked_checkpoint_directory_is_preserved(tmp_path):
    history = HistoryStore(tmp_path / "sessions")
    state = history.create(config_fingerprint="fixture", model_base_url="fixture")
    sid = state.session_id
    target = tmp_path / "independent"
    target.mkdir()
    original = target / "original.txt"
    original.write_bytes(b"independent bytes")
    path = history.code_checkpoints_dir(sid)
    path.symlink_to(target, target_is_directory=True)
    with pytest.raises(HistoryInvariantError, match="checkpoint"):
        history.archive_session(sid, remove_active=True)
    assert path.is_symlink() and original.read_bytes() == b"independent bytes"
    assert history.history_path(sid).is_file()


def test_checkpoint_restore_owns_session_until_receipt(make_config, tmp_path, monkeypatch):
    from swaag import runtime as runtime_module
    runtime, state, root, target = make_runtime(make_config, tmp_path)
    history = runtime.history
    peer = HistoryStore(history.root)
    checkpoint = runtime.create_code_checkpoint(state, workspace_root=str(root))
    target.write_bytes(b"later workspace contents")
    original_restore = runtime_module.restore_tree
    entered, release = threading.Event(), threading.Event()

    def hold_restore(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original_restore(*args, **kwargs)

    monkeypatch.setattr(runtime_module, "restore_tree", hold_restore)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(runtime.restore_code_checkpoint, state,
                             checkpoint_ref=checkpoint["checkpoint_id"], workspace_root=str(root))
        try:
            assert entered.wait(5)
            with pytest.raises(RuntimeError, match="owned"):
                peer.archive_session(state.session_id, remove_active=True)
        finally:
            release.set()
        assert future.result(timeout=5)["checkpoint_id"] == checkpoint["checkpoint_id"]
    assert target.read_bytes() == b"original workspace contents\n"
    assert history.history_path(state.session_id).is_file()


def test_checkpoint_session_allows_verified_copy_without_retirement(make_config, tmp_path):
    runtime, state, root, target = make_runtime(make_config, tmp_path)
    history = runtime.history
    sid = state.session_id
    checkpoint = runtime.create_code_checkpoint(state, workspace_root=str(root))
    original = history.read_history(sid)
    result = history.archive_session(sid, remove_active=False)
    assert result["event_count"] == len(original)
    assert history.read_history(sid) == original
    assert Path(checkpoint["storage_path"], "files", target.name).read_bytes() == target.read_bytes()
    target.write_bytes(b"later content")
    runtime.restore_code_checkpoint(state, checkpoint_ref=checkpoint["checkpoint_id"],
                                    workspace_root=str(root))
    assert target.read_bytes() == b"original workspace contents\n"
