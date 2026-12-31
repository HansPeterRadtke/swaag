from __future__ import annotations

import json
from pathlib import Path

import pytest

from swaag.history import HistoryStore
from swaag.cli import main

@pytest.fixture(autouse=True)
def isolated_cli_test_storage(tmp_path, monkeypatch):
    """No CLI test may initialize the configured owner's persistent stores."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SWAAG_CONFIG", raising=False)
    for key, value in {
        "SWAAG__SESSIONS__ROOT": str(tmp_path / "sessions"),
        "SWAAG__AGENT_DATA__ROOT": str(tmp_path / "agent-data"),
        "SWAAG__LOGGING__FILE_PATH": str(tmp_path / "operations.jsonl"),
        "SWAAG__TOOLS__READ_ROOTS": json.dumps([str(tmp_path)]),
        "SWAAG__MODEL__BASE_URL": "http://127.0.0.1:9999",
        "SWAAG__MODEL__CACHE_ENABLED": "false",
        "SWAAG__RETRIEVAL__BACKEND": "unavailable",
    }.items():
        monkeypatch.setenv(key, value)






def test_cli_blank_ask_without_deferred_work_never_constructs_model(tmp_path, monkeypatch, capsys) -> None:
    sessions = tmp_path / "blank-sessions"
    monkeypatch.setenv("SWAAG__SESSIONS__ROOT", str(sessions))
    monkeypatch.setattr("swaag.cli.AgentRuntime", lambda config: (_ for _ in ()).throw(AssertionError("model runtime constructed")))
    assert main(["ask", "   "]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.strip() == "No prompt provided and no deferred task queued"



def test_cli_control_and_status_do_not_require_model_runtime(tmp_path, monkeypatch, capsys) -> None:
    sessions_root = tmp_path / "local-control-sessions"
    monkeypatch.setenv("SWAAG__SESSIONS__ROOT", str(sessions_root))
    store = HistoryStore(sessions_root)
    state = store.create(config_fingerprint="cfg", model_base_url="", session_name="owner-task", session_name_source="explicit")
    from swaag.model import ModelBackendSlotAdmissionError
    monkeypatch.setattr("swaag.cli.AgentRuntime", lambda config: (_ for _ in ()).throw(ModelBackendSlotAdmissionError("booking unavailable")))

    assert main(["control", "cancel", "--session", "owner-task"]) == 0
    control = capsys.readouterr()
    assert "Queued control message" in control.out
    assert len(store.list_pending_control_messages(state.session_id)) == 1

    assert main(["communication", "ask-status", "what is happening?", "--session", "owner-task"]) == 0
    status = capsys.readouterr()
    assert status.out.strip() == "owner-task is idle. 1 control message is pending."

    # Default control target must prefer a running session over the latest
    # idle session, as the original AgentRuntime.queue_control_message did.
    active_state = store.create(config_fingerprint="cfg", model_base_url="", session_name="active-task", session_name_source="explicit")
    store.set_active_run(active_state.session_id, run_id="run_active", user_text="working")
    assert main(["control", "interrupt now"]) == 0
    assert len(store.list_pending_control_messages(active_state.session_id)) == 1
    assert len(store.list_pending_control_messages(state.session_id)) == 1
    capsys.readouterr()



def test_cli_idle_status_never_constructs_model_runtime(tmp_path, monkeypatch, capsys) -> None:
    sessions_root = tmp_path / "idle-status-sessions"
    monkeypatch.setenv("SWAAG__SESSIONS__ROOT", str(sessions_root))
    store = HistoryStore(sessions_root)
    store.create(config_fingerprint="cfg", model_base_url="", session_name="owner-task", session_name_source="explicit")
    monkeypatch.setattr(
        "swaag.cli.AgentRuntime",
        lambda config: (_ for _ in ()).throw(AssertionError("model runtime constructed for idle status")),
    )

    assert main(["communication", "ask-status", "what is happening?", "--session", "owner-task"]) == 0
    captured = capsys.readouterr()
    assert captured.out.strip() == "owner-task is idle."
    assert captured.err == ""


def test_cli_status_dead_active_pid_returns_immediately_without_model(tmp_path, monkeypatch, capsys) -> None:
    sessions_root = tmp_path / "stale-active-status"
    monkeypatch.setenv("SWAAG__SESSIONS__ROOT", str(sessions_root))
    store = HistoryStore(sessions_root)
    state = store.create(config_fingerprint="cfg", model_base_url="", session_name="owner-task", session_name_source="explicit")
    store.set_active_run(state.session_id, run_id="run-stale", user_text="working")
    active_path = store.active_run_path(state.session_id)
    active = json.loads(active_path.read_text())
    active["pid"] = 999_999_999
    active_path.write_text(json.dumps(active))
    store.enqueue_control_message(state.session_id, "preserve this pending instruction", source="test")
    journal = store.history_path(state.session_id)
    exact_journal_before = journal.read_bytes()
    exact_active_before = active_path.read_bytes()
    monkeypatch.setattr(
        "swaag.cli.AgentRuntime",
        lambda config: (_ for _ in ()).throw(AssertionError("model runtime constructed for stale status")),
    )

    assert main(["communication", "ask-status", "Are you still working?", "--session", "owner-task"]) == 0
    captured = capsys.readouterr()
    assert captured.out.strip() == "owner-task is not running; its last execution marker is stale. 1 control message is pending."
    assert captured.err == ""
    assert journal.read_bytes() == exact_journal_before
    assert active_path.read_bytes() == exact_active_before
    assert [item["message"] for item in store._pending_control_snapshot(state.session_id)] == [
        "preserve this pending instruction"
    ]


def test_cli_status_unknown_pid_permission_is_not_claimed_stale(tmp_path, monkeypatch, capsys) -> None:
    sessions_root = tmp_path / "unknown-pid-status"
    monkeypatch.setenv("SWAAG__SESSIONS__ROOT", str(sessions_root))
    store = HistoryStore(sessions_root)
    state = store.create(config_fingerprint="cfg", model_base_url="", session_name="owner-task", session_name_source="explicit")
    store.set_active_run(state.session_id, run_id="run-active", user_text="working")
    marker = store.active_run_path(state.session_id)
    active = json.loads(marker.read_text())
    active["pid"] = 34567
    marker.write_text(json.dumps(active))
    original_marker = marker.read_bytes()
    journal = store.history_path(state.session_id)
    original_journal = journal.read_bytes()
    def deny_pid_probe(pid, sig):
        assert pid == 34567 and sig == 0
        raise PermissionError("cannot inspect another process")
    monkeypatch.setattr("swaag.cli.os.kill", deny_pid_probe)
    from swaag.model import ModelBackendSlotAdmissionError
    monkeypatch.setattr("swaag.cli.AgentRuntime", lambda config: (_ for _ in ()).throw(ModelBackendSlotAdmissionError("booking unavailable")))
    assert main(["communication", "ask-status", "Are you still working?", "--session", "owner-task"]) == 0
    answer = capsys.readouterr().out
    assert "last execution marker is stale" not in answer
    assert "owner-task is " in answer
    assert marker.read_bytes() == original_marker
    assert journal.read_bytes() == original_journal


def test_cli_status_runtime_backend_failure_falls_back_without_traceback(tmp_path, monkeypatch, capsys) -> None:
    sessions_root = tmp_path / "status-runtime-fallback"
    monkeypatch.setenv("SWAAG__SESSIONS__ROOT", str(sessions_root))
    store = HistoryStore(sessions_root)
    state = store.create(config_fingerprint="cfg", model_base_url="", session_name="owner-task", session_name_source="explicit")
    store.set_active_run(state.session_id, run_id="run-status-fallback", user_text="working")

    class _Runtime:
        history = store

    monkeypatch.setattr("swaag.cli.AgentRuntime", lambda config: _Runtime())
    monkeypatch.setattr(
        "swaag.cli._run_communication",
        lambda runtime, args: (_ for _ in ()).throw(__import__("requests").HTTPError("backend denied")),
    )
    assert main(["communication", "ask-status", "what is happening?", "--session", "owner-task"]) == 0
    captured = capsys.readouterr()
    assert captured.out.strip().startswith("owner-task is ")
    assert "Status model unavailable (HTTPError); using durable local status." in captured.err
    assert "Traceback" not in captured.err

def test_cli_named_ask_incomplete_turn_returns_nonzero_without_hiding_answer(monkeypatch, capsys):
    from types import SimpleNamespace
    from swaag import cli

    class Runtime:
        def create_or_load_user_session(self, name):
            return SimpleNamespace(session_name=name)
        def run_turn_in_session(self, state, prompt):
            assert prompt == "read source.txt"
            return SimpleNamespace(session_id="session_test", assistant_text="Task incomplete.",
                                   termination_reason="consecutive_capability_discovery_exhausted")

    monkeypatch.setattr(cli, "AgentRuntime", lambda config: Runtime())
    assert cli.main(["ask", "--session", "bounded-failure", "read source.txt"]) == 3
    out = capsys.readouterr()
    assert out.out.strip() == "Task incomplete."
    assert "session_test" in out.err


def test_cli_ask_uses_in_process_persistent_orchestrator_by_default(capsys, monkeypatch) -> None:
    calls: list[str] = []

    class _State:
        session_id = "orchestrator-session"
        session_name = "SWAAG Orchestrator"

    class _OrchestratorRuntime:
        def create_or_load_user_session(self, session_ref):
            assert session_ref == "SWAAG Orchestrator"
            return _State()

    class _Service:
        orchestrator_runtime = _OrchestratorRuntime()

        def iter_orchestrator_message(self, message):
            calls.append(message)
            yield {"event":"assistant_progress", "assistant_text":"checking"}
            yield {"event":"completed", "result":{"session_id": "orchestrator-session", "answer": "foreground answer"}}

        def close(self):
            calls.append("closed")

    monkeypatch.setattr(
        "swaag.cli.CommunicationService.from_runtime",
        lambda runtime: _Service(),
    )

    assert main(["ask", "  exact foreground wording  "]) == 0
    captured = capsys.readouterr()
    assert captured.out.strip() == "checking\nforeground answer"
    assert calls == ["  exact foreground wording  ", "closed"]
    assert "SWAAG Orchestrator" in captured.err


def test_cli_chat_uses_in_process_persistent_orchestrator_by_default(capsys, monkeypatch) -> None:
    calls: list[str] = []
    lines = iter(["hello orchestrator", "/quit"])

    class _State:
        session_id = "orchestrator-session"
        session_name = "SWAAG Orchestrator"

    class _OrchestratorRuntime:
        def create_or_load_user_session(self, session_ref):
            assert session_ref == "SWAAG Orchestrator"
            return _State()

    class _Service:
        orchestrator_runtime = _OrchestratorRuntime()

        def iter_orchestrator_message(self, message):
            calls.append(message)
            yield {"event":"completed", "result":{"session_id": "orchestrator-session", "answer": "chat answer"}}

        def close(self):
            calls.append("closed")

    monkeypatch.setattr(
        "swaag.cli.CommunicationService.from_runtime",
        lambda runtime: _Service(),
    )
    monkeypatch.setattr("builtins.input", lambda prompt: next(lines))

    assert main(["chat"]) == 0
    captured = capsys.readouterr()
    assert "SWAAG Orchestrator" in captured.out
    assert "chat answer" in captured.out
    assert calls == ["hello orchestrator", "closed"]

def test_cli_tools_command(capsys) -> None:
    rc = main(["tools"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "echo" in out
    assert "read_text" in out



def test_cli_doctor_without_session_uses_isolated_diagnostic_session(monkeypatch, capsys, make_config) -> None:
    config = make_config()
    calls = []

    class FakeRuntime:
        def __init__(self, config):
            self.config = config

        def doctor(self, *, session_id=None):
            calls.append(session_id)
            return {
                "session_id": "diagnostic-session",
                "health": {"status": "ok"},
                "tokenize_probe_tokens": 2,
                "json_probe": "yes",
                "schema_probe": {"answer": "yes"},
            }

    monkeypatch.setattr("swaag.cli.load_config", lambda _: config)
    monkeypatch.setattr("swaag.cli.AgentRuntime", FakeRuntime)
    assert main(["doctor", "--json"]) == 0
    assert calls == [None]
    assert '"session_id": "diagnostic-session"' in capsys.readouterr().out


def test_cli_doctor_explicit_session_preserves_requested_target(monkeypatch, make_config) -> None:
    config = make_config()
    calls = []

    class FakeRuntime:
        def __init__(self, config):
            self.config = config
        def resolve_session_ref(self, ref, latest_if_none=False):
            return "resolved-session"

        def doctor(self, *, session_id=None):
            calls.append(session_id)
            return {
                "session_id": session_id,
                "health": {"status": "ok"},
                "tokenize_probe_tokens": 2,
                "json_probe": "yes",
                "schema_probe": {"answer": "yes"},
            }

    monkeypatch.setattr("swaag.cli.load_config", lambda _: config)
    monkeypatch.setattr("swaag.cli.AgentRuntime", FakeRuntime)
    assert main(["doctor", "--session", "named-session", "--json"]) == 0
    assert calls == ["resolved-session"]


def test_cli_budget_demo(capsys, monkeypatch, make_config) -> None:
    # The CLI rendering check must not read or fill the host replay cache.
    config = make_config()
    monkeypatch.setattr("swaag.cli.load_config", lambda paths: config)
    monkeypatch.setattr("swaag.model.LlamaCppClient.tokenize", lambda self, text: max(1, len(text) // 4))
    monkeypatch.setattr("swaag.model.LlamaCppClient.tokenize_selection", lambda self, text: max(1, len(text) // 4))
    monkeypatch.setattr(
        "swaag.model.LlamaCppClient.render_chat_prompt",
        lambda self, messages: {
            "prompt": "\n".join(item["content"] for item in messages),
            "chat_template_sha256": "a" * 64,
            "prompt_protocol_sha256": "b" * 64,
        },
    )
    monkeypatch.setattr(
        "swaag.model.LlamaCppClient.context_limit_resolution",
        lambda self: (self.config.model.context_limit, "configured:test"),
    )
    rc = main(["budget-demo", "hello"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "[action]" in out



def test_cli_edit_dry_run(tmp_path: Path, capsys, monkeypatch) -> None:
    sessions_root = tmp_path / "sessions"
    monkeypatch.setenv("SWAAG__SESSIONS__ROOT", str(sessions_root))
    monkeypatch.setenv("SWAAG__TOOLS__READ_ROOTS", json.dumps([str(tmp_path)]))
    monkeypatch.setenv("SWAAG__MODEL__BASE_URL", "http://127.0.0.1:9999")
    path = tmp_path / "sample.txt"
    path.write_text("hello", encoding="utf-8")
    rc = main(["edit-dry-run", str(path), "replace_pattern_all", "--pattern", "hello", "--replacement", "world"])
    captured = capsys.readouterr()
    out = captured.out
    assert rc == 0
    assert "world" in out
    session_id = captured.err.strip().removeprefix("[session=").removesuffix("]")
    events = HistoryStore(sessions_root).read_history(session_id)
    assert any(event.event_type == "tool_called" for event in events)
    assert any(event.event_type == "file_read_for_edit" for event in events)
    assert any(event.event_type == "edit_previewed" for event in events)



def test_cli_history_show_replay_and_diff(tmp_path: Path, capsys, monkeypatch) -> None:
    sessions_root = tmp_path / "sessions"
    monkeypatch.setenv("SWAAG__SESSIONS__ROOT", str(sessions_root))
    monkeypatch.setenv("SWAAG__TOOLS__READ_ROOTS", json.dumps([str(tmp_path)]))
    monkeypatch.setenv("SWAAG__MODEL__BASE_URL", "http://127.0.0.1:9999")
    path = tmp_path / "sample.txt"
    path.write_text("hello", encoding="utf-8")
    rc = main(["edit-dry-run", str(path), "replace_pattern_all", "--pattern", "hello", "--replacement", "world"])
    assert rc == 0
    session_id = capsys.readouterr().err.strip().removeprefix("[session=").removesuffix("]")

    rc = main(["history", "show", session_id, "--event-type", "tool_called"])
    out = capsys.readouterr().out
    assert rc == 0
    assert '"type":"tool_called"' in out

    rc = main(["history", "replay", session_id])
    out = capsys.readouterr().out
    assert rc == 0
    assert '"session_id":' in out

    rc = main(["history", "diff", session_id])
    out = capsys.readouterr().out
    assert rc == 0
    assert '"match": true' in out.lower()


def test_cli_control_history_detail_and_checkpoint_round_trip(tmp_path: Path, capsys, monkeypatch) -> None:
    sessions_root = tmp_path / "sessions"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    sample = workspace / "sample.txt"
    sample.write_text("hello", encoding="utf-8")

    monkeypatch.setenv("SWAAG__SESSIONS__ROOT", str(sessions_root))
    monkeypatch.setenv("SWAAG__TOOLS__READ_ROOTS", json.dumps([str(workspace)]))
    monkeypatch.setenv("SWAAG__MODEL__BASE_URL", "http://127.0.0.1:9999")

    store = HistoryStore(sessions_root)
    state = store.create(
        config_fingerprint="cfg",
        model_base_url="http://example.test",
        session_name="alpha",
        session_name_source="explicit",
    )
    store.set_active_run(state.session_id, run_id="run_1", user_text="working")
    rebuilt = store.rebuild_from_history(state.session_id, write_projections=False)
    store.record_event(
        rebuilt,
        "shell_command_completed",
        {
            "command": "cp src.txt dst.txt",
            "cwd_before": str(workspace),
            "cwd_after": str(workspace),
            "env_overrides": {},
            "unset_vars": [],
            "exit_code": 0,
            "stdout": "",
            "stderr": "",
        },
    )

    assert main(["control", "Keep going but answer numerically.", "--session", "alpha"]) == 0
    control_out = capsys.readouterr().out
    assert "Queued control message" in control_out
    pending = store.list_pending_control_messages(state.session_id)
    assert len(pending) == 1

    assert main(["history", "detail", "alpha", "What exact command copied src.txt to dst.txt?"]) == 0
    detail_out = capsys.readouterr().out
    assert "cp src.txt dst.txt" in detail_out

    assert main(["checkpoint", "create", "--session", "alpha", "--label", "before-edit", "--workspace", str(workspace)]) == 0
    create_out = capsys.readouterr().out
    assert "Checkpoint created:" in create_out

    sample.write_text("changed", encoding="utf-8")
    assert main(["checkpoint", "restore", "--session", "alpha", "--workspace", str(workspace)]) == 0
    restore_out = capsys.readouterr().out
    assert "Restored checkpoint" in restore_out
    assert sample.read_text(encoding="utf-8") == "hello"


def test_orchestrator_load_rolls_over_uncertain_model_request_without_replay(tmp_path, make_config) -> None:
    from swaag.communication import CommunicationService
    from swaag.runtime import AgentRuntime

    config = make_config()
    runtime = AgentRuntime(config, model_client=object())
    blocked = runtime.create_or_load_user_session("SWAAG Orchestrator")
    runtime.history.record_event(blocked, "model_request_sent", {
        "call_id": "uncertain-original", "kind": "agent_action", "attempt": 1,
        "prompt_mode": "standard", "request": {"prompt": "original"},
        "budget_report": {},
    })
    before = runtime.history.history_path(blocked.session_id).read_bytes()
    service = CommunicationService(runtime, orchestrator_runtime=runtime)
    recovered = service._load_orchestrator_state()
    after = runtime.history.history_path(blocked.session_id).read_bytes()
    assert recovered.session_id != blocked.session_id
    assert recovered.session_name == f"SWAAG Orchestrator Recovery {blocked.session_id[-8:]}"
    assert before == after
    assert runtime.history.has_unresolved_model_request(blocked.session_id)
    assert not runtime.history.has_unresolved_model_request(recovered.session_id)
    # The recovered session is stable both within the process and after restart.
    assert service._load_orchestrator_state().session_id == recovered.session_id
    service.close()
    restarted = CommunicationService(runtime, orchestrator_runtime=runtime)
    try:
        assert restarted._load_orchestrator_state().session_id == recovered.session_id
        assert runtime.history.history_path(blocked.session_id).read_bytes() == before
    finally:
        restarted.close()


def test_orchestrator_rolls_over_uncertain_effectful_tool_without_replaying(make_config) -> None:
    from swaag.communication import CommunicationService
    from swaag.runtime import AgentRuntime

    runtime = AgentRuntime(make_config(), model_client=object())
    blocked = runtime.create_or_load_user_session("SWAAG Orchestrator")
    runtime.history.record_event(blocked, "tool_dispatch_intent", {
        "call_id": "unknown-effect", "tool_name": "write_file",
        "tool_kind": "side_effect",
    })
    original = runtime.history.history_path(blocked.session_id).read_bytes()
    assert runtime.history.has_unresolved_tool_effect(blocked.session_id)
    service = CommunicationService(runtime, orchestrator_runtime=runtime)
    try:
        recovered = service._load_orchestrator_state()
        assert recovered.session_id != blocked.session_id
        assert not runtime.history.has_unresolved_tool_effect(recovered.session_id)
        assert runtime.history.history_path(blocked.session_id).read_bytes() == original
    finally:
        service.close()
