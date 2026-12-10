"""Public execution and direct binary/text derivative boundary, fixture only."""
import json
from pathlib import Path

import pytest

from swaag.attachments import AttachmentStore
from swaag.environment.artifacts import TextArtifactStore
from swaag.events import DELETION_CANDIDATE_MANIFEST
from swaag.history import HistoryStore, HistoryDeletionGapError
from swaag.runtime import AgentRuntime
from swaag.session_lock import session_execution_lock, session_control_lock
from tests.test_history_deletion_readonly import staged, snapshot
from tests.test_history_deletion_mixed import SID, KEEP, ERASE


@pytest.mark.parametrize("lock", [session_execution_lock, session_control_lock])
def test_staged_lock_rejected_before_creating_lockfile(tmp_path, lock):
    root, _, _ = staged(tmp_path, True)
    reader = HistoryStore(root)
    before = snapshot(root)
    with pytest.raises(HistoryDeletionGapError):
        with lock(reader, SID):
            pytest.fail("staged history acquired an execution/control lock")
    assert snapshot(root) == before


@pytest.mark.parametrize("injected", [False, True])
def test_agent_runtime_refuses_quarantine_before_initializing_any_stores(tmp_path, make_config, injected):
    root, _, _ = staged(tmp_path, True)
    cfg = make_config()
    cfg.embedding_index.enabled = False
    cfg.sessions.root = tmp_path / "ordinary" if injected else root
    history = HistoryStore(root) if injected else None
    before = snapshot(root)
    with pytest.raises(RuntimeError, match="quarantined|read-only"):
        AgentRuntime(cfg, model_client=object(), history_store=history)
    assert snapshot(root) == before
    if injected:
        assert not cfg.sessions.root.exists()


@pytest.mark.parametrize("kind", ["attachment", "artifact"])
def test_direct_derivative_constructor_refuses_candidate_before_io(tmp_path, kind):
    root, _, _ = staged(tmp_path, True)
    before = snapshot(root)
    with pytest.raises(RuntimeError, match="quarantined"):
        if kind == "attachment":
            AttachmentStore(root, max_upload_bytes=1000)
        else:
            TextArtifactStore(root, SID)
    assert snapshot(root) == before


def test_open_attachment_store_fences_payload_and_new_blobs(tmp_path):
    root, _, _ = staged(tmp_path, False)
    ordinary = tmp_path / "ordinary"
    store = AttachmentStore(ordinary, max_upload_bytes=1000)
    ref = store.add_bytes(b"fixture original", original_name="fixture.txt")
    marker = ordinary / DELETION_CANDIDATE_MANIFEST
    marker.write_bytes((root / marker.name).read_bytes())
    before = snapshot(ordinary)
    for attempt in (lambda:store.path_for(ref), lambda:store.read_bytes(ref),
                    lambda:store.add_bytes(b"later", original_name="later.txt"),
                    lambda:store.public_metadata(ref)):
        with pytest.raises(RuntimeError, match="quarantined"):
            attempt()
    assert snapshot(ordinary) == before
    marker.unlink()
    before = snapshot(ordinary)
    with pytest.raises(RuntimeError, match="quarantined"):
        store.read_bytes(ref)
    assert snapshot(ordinary) == before


def test_open_artifact_store_fences_payload_new_files_and_archive(tmp_path):
    root, _, _ = staged(tmp_path, False)
    ordinary = tmp_path / "ordinary"
    store = TextArtifactStore(ordinary, SID)
    artifact = store.create("fixture original", kind="fixture")
    external = tmp_path / "source.txt"
    external.write_text("fixture source")
    marker = ordinary / DELETION_CANDIDATE_MANIFEST
    marker.write_bytes((root / marker.name).read_bytes())
    before = snapshot(ordinary)
    for attempt in (lambda:store.get(artifact.artifact_id),
                    lambda:store.read(artifact.artifact_id),
                    lambda:store.create("later", kind="fixture"),
                    lambda:store.create_from_file(external, kind="fixture"),
                    store.archive):
        with pytest.raises(RuntimeError, match="quarantined"):
            attempt()
    assert snapshot(ordinary) == before
    marker.unlink()
    before = snapshot(ordinary)
    with pytest.raises(RuntimeError, match="quarantined"):
        store.get(artifact.artifact_id)
    assert snapshot(ordinary) == before


@pytest.mark.parametrize("mode", ["create", "restore"])
def test_code_checkpoint_refused_before_any_workspace_effect(tmp_path, make_config, mode):
    root, _, _ = staged(tmp_path, False)
    cfg = make_config()
    cfg.embedding_index.enabled = False
    cfg.sessions.root = tmp_path / "ordinary"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    target = workspace / "fixture.txt"
    target.write_text("original")
    cfg.tools.read_roots = [workspace]
    runtime = AgentRuntime(cfg, model_client=object())
    state = runtime.history.create(config_fingerprint="fixture", model_base_url="fixture", session_id=SID)
    if mode == "restore":
        checkpoint = runtime.create_code_checkpoint(state, workspace_root=str(workspace))
        target.write_text("later unrelated work")
    marker = cfg.sessions.root / DELETION_CANDIDATE_MANIFEST
    marker.write_bytes((root / marker.name).read_bytes())
    before = snapshot(cfg.sessions.root)
    workspace_before = snapshot(workspace)
    with pytest.raises(HistoryDeletionGapError):
        if mode == "create":
            runtime.create_code_checkpoint(state, workspace_root=str(workspace))
        else:
            runtime.restore_code_checkpoint(state, checkpoint_ref=checkpoint["checkpoint_id"],
                                            workspace_root=str(workspace))
    assert snapshot(cfg.sessions.root) == before
    assert snapshot(workspace) == workspace_before


@pytest.mark.parametrize("args", [["sessions","--json"], ["history","show",SID],
                                  ["history","detail",SID,KEEP]])
def test_cli_can_read_candidate_without_runtime_or_log_initialization(tmp_path, make_config, monkeypatch, capsys, args):
    from swaag import cli
    root, events, _ = staged(tmp_path, True)
    cfg = make_config()
    cfg.embedding_index.enabled = False
    cfg.sessions.root = root
    monkeypatch.setattr(cli, "load_config", lambda paths: cfg)
    before = snapshot(root)
    assert cli.main(args) == 0
    captured = capsys.readouterr()
    assert ERASE not in captured.out
    if args[0] == "sessions":
        assert json.loads(captured.out)[0]["session_id"] == SID
    elif args[1] == "show":
        rows = [json.loads(line) for line in captured.out.splitlines()]
        assert len(rows) == len(events)
    else:
        assert KEEP in captured.out
    assert snapshot(root) == before


@pytest.mark.parametrize("args", [["history","replay",SID], ["history","native-resume-status",SID],
                                  ["checkpoint","list","--session",SID], ["ask","fixture"],
                                  ["communication","serve"]])
def test_cli_does_not_initialize_runtime_or_log_for_refused_candidate_command(tmp_path, make_config, monkeypatch, capsys, args):
    from swaag import cli
    root, _, _ = staged(tmp_path, True)
    cfg = make_config()
    cfg.embedding_index.enabled = False
    cfg.sessions.root = root
    monkeypatch.setattr(cli, "load_config", lambda paths: cfg)
    before = snapshot(root)
    # No provider is invoked even in baseline. A runtime/log constructor is
    # itself an unexpected ordinary execution setup for this candidate.
    def forbidden(*args, **kwargs):
        pytest.fail("ordinary runtime/log initialization on candidate")
    monkeypatch.setattr(cli, "AgentRuntime", forbidden)
    monkeypatch.setattr(cli, "configure_operations_log", forbidden)
    from swaag import telemetry_export
    monkeypatch.setattr(telemetry_export, "configure_otlp_export_from_environment", forbidden)
    assert cli.main(args) == 1
    assert "read-only" in capsys.readouterr().err
    assert snapshot(root) == before


def test_explicit_candidate_inspection_cannot_create_an_absent_root(tmp_path):
    root = tmp_path / "absent"
    reader = HistoryStore(root, require_deletion_candidate=True)
    assert reader.is_deletion_candidate()
    with pytest.raises(HistoryDeletionGapError):
        reader.list_session_entries()
    assert not root.exists()


def test_candidate_marker_access_failure_is_not_verified_absence(tmp_path, monkeypatch):
    root = tmp_path / "ordinary"
    root.mkdir()
    marker = root / DELETION_CANDIDATE_MANIFEST
    original = Path.lstat

    def inaccessible(path, *args, **kwargs):
        if path == marker:
            raise PermissionError("fixture marker is inaccessible")
        return original(path, *args, **kwargs)

    before = snapshot(root)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "lstat", inaccessible)
        reader = HistoryStore(root)
        assert reader.is_deletion_candidate()
        with pytest.raises(HistoryDeletionGapError):
            reader.list_session_entries()
    assert snapshot(root) == before
    assert reader.is_deletion_candidate()
    with pytest.raises(HistoryDeletionGapError):
        reader._sqlite_connect()
    assert snapshot(root) == before


def test_cli_probe_cannot_fall_back_to_writable_history_if_marker_vanishes(
        tmp_path, make_config, monkeypatch, capsys):
    from swaag import cli
    root, _, _ = staged(tmp_path, False)
    cfg = make_config()
    cfg.sessions.root = root
    monkeypatch.setattr(cli, "load_config", lambda paths: cfg)
    observed = []

    def vanished(*args, **kwargs):
        (root / DELETION_CANDIDATE_MANIFEST).unlink()
        observed.append(snapshot(root))
        return HistoryStore(*args, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail("ordinary runtime/log initialization on candidate")

    monkeypatch.setattr(cli, "HistoryStore", vanished)
    monkeypatch.setattr(cli, "AgentRuntime", forbidden)
    monkeypatch.setattr(cli, "configure_operations_log", forbidden)
    assert cli.main(["sessions", "--json"]) == 1
    assert observed and snapshot(root) == observed[0]
    assert "quarantine marker" in capsys.readouterr().err


def test_direct_candidate_tools_are_inspection_only_without_environment(tmp_path, make_config, monkeypatch):
    from swaag.tools import registry, history
    from tests.test_history_deletion_candidate import stage_fixture, SID as cid, KEEP as retained, ERASE as erased
    fixture, _, fence, root = stage_fixture(tmp_path)
    cfg = make_config()
    cfg.sessions.root = root
    cfg.embedding_index.enabled = True
    cfg.tools.enabled = ["history_search", "history_window", "history_analyze", "read_file"]

    def forbidden(*args, **kwargs):
        pytest.fail("candidate inspection initialized an environment or provider")

    monkeypatch.setattr(registry, "AgentEnvironment", forbidden)
    monkeypatch.setattr(history, "build_embedding_provider", forbidden)
    tools = registry.ToolRegistry()
    before = snapshot(root)
    cases = [
        ("history_search", {"query": retained, "session_ref": cid}, "matches"),
        ("history_window", {"start_sequence": 1, "limit": 20, "session_ref": cid}, "events"),
        ("history_analyze", {"query": "What happened?", "session_ref": cid}, "uncertainties"),
    ]
    for name, args, expected_key in cases:
        tool, context, invocation = tools.prepare(name, args, cfg, fixture[1], semantic_call=forbidden)
        assert context.history_inspection_only and context.environment is None
        assert context.semantic_call is None
        result = tools.execute_prepared(tool, context, invocation)
        assert result.output[expected_key]
        assert erased not in json.dumps(result.output)
        if name == "history_analyze":
            assert result.output["source_sequences"] == list(fence.gap_sequences)
            assert result.output["candidate_root_causes"] == []
    with pytest.raises(RuntimeError, match="read-only"):
        tools.prepare("read_file", {"path": "forbidden"}, cfg, fixture[1])
    cfg.tools.enabled = ["history_window"]
    with pytest.raises(PermissionError):
        tools.prepare("history_search", {"query": retained, "session_ref": cid}, cfg, fixture[1])
    assert snapshot(root) == before


def test_prepared_candidate_tool_cannot_fall_back_after_marker_removal(tmp_path, make_config):
    from swaag.tools.registry import ToolRegistry
    from tests.test_history_deletion_candidate import stage_fixture, SID as cid, KEEP as retained
    fixture, _, _, root = stage_fixture(tmp_path)
    cfg = make_config()
    cfg.sessions.root = root
    cfg.tools.enabled = ["history_search"]
    tools = ToolRegistry()
    prepared = tools.prepare("history_search", {"query": retained, "session_ref": cid}, cfg, fixture[1])
    (root / DELETION_CANDIDATE_MANIFEST).unlink()
    before = snapshot(root)
    with pytest.raises(HistoryDeletionGapError):
        tools.execute_prepared(*prepared)
    assert snapshot(root) == before


def test_prepared_ordinary_tool_is_refused_when_candidate_marker_appears(tmp_path, make_config):
    from swaag.tools.registry import ToolRegistry
    from tests.test_history_deletion_candidate import stage_fixture
    fixture, _, _, root = stage_fixture(tmp_path)
    cfg = make_config()
    cfg.sessions.root = tmp_path / "ordinary"
    cfg.sessions.root.mkdir()
    cfg.tools.enabled = ["read_file"]
    cfg.tools.read_roots = [tmp_path]
    target = tmp_path / "permitted.txt"
    target.write_text("ordinary synthetic file")
    tools = ToolRegistry()
    prepared = tools.prepare("read_file", {"path": str(target)}, cfg, fixture[1])
    marker = cfg.sessions.root / DELETION_CANDIDATE_MANIFEST
    marker.write_bytes((root / marker.name).read_bytes())
    before = snapshot(cfg.sessions.root)
    with pytest.raises(RuntimeError, match="read-only"):
        tools.execute_prepared(*prepared)
    assert snapshot(cfg.sessions.root) == before
