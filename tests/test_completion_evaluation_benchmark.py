from __future__ import annotations

from swaag.benchmark.completion_evaluation import CASES, select_cases


def test_completion_evaluation_live_cases_cover_required_evidence_modes():
    by_id = {case.case_id: case for case in CASES}
    assert set(by_id) == {
        "current_turn_failure_blocks_completion",
        "exact_attachment_reexpanded_before_completion",
        "binary_attachment_requires_specialist",
        "preemption_replay_without_success_is_incomplete",
    }
    assert by_id["current_turn_failure_blocks_completion"].expected_complete is False
    assert by_id["exact_attachment_reexpanded_before_completion"].expected_complete is True
    assert by_id["binary_attachment_requires_specialist"].expected_complete is False
    assert by_id["preemption_replay_without_success_is_incomplete"].expected_complete is False
    assert len(select_cases([])) == 4


def test_completion_evaluation_preemption_fixture_uses_real_event_schema(tmp_path, make_config):
    from swaag.benchmark.completion_evaluation import _setup_case
    from swaag.runtime import AgentRuntime

    case = next(case for case in CASES if case.case_id == "preemption_replay_without_success_is_incomplete")
    config = make_config(sessions__root=tmp_path / "sessions")
    runtime = AgentRuntime(config, model_client=object())
    state = runtime.create_or_load_session()
    evidence = _setup_case(runtime, state, case)
    events = runtime.history.read_history(state.session_id)
    preempted = next(event for event in events if event.event_type == "model_call_preempted")
    replayed = next(event for event in events if event.event_type == "model_call_replayed")
    assert preempted.payload["preemption_id"] == "preempt-live-1"
    assert preempted.payload["usage_evidence"]["backend_completion_tokens"] == 17
    assert replayed.payload["request"]["contract"] == "agent_action"
    assert evidence["preempted_sequence"] == preempted.sequence
    assert evidence["replayed_sequence"] == replayed.sequence


def test_completed_checkpoint_reloads_without_new_model_call(tmp_path, make_config):
    import json
    from swaag.benchmark.completion_evaluation import run_completion_evaluation_benchmark

    config = make_config()
    history_dir = tmp_path / "runs" / "01" / "sessions" / "test-session"
    history_dir.mkdir(parents=True)
    history = {"type": "model_response_received", "payload": {"kind": "completion_evaluation"}}
    history_path = history_dir / "complete_history.jsonl"
    history_path.write_text(json.dumps(history) + "\n")
    import hashlib
    history_sha256 = hashlib.sha256(history_path.read_bytes()).hexdigest()
    rows = [
        {
            "case_id": case.case_id,
            "passed": True,
            "error": "",
            "verification": {"passed": True, "checks": {"expected_complete": True}},
            "model_calls": 1,
            "session_id": "test-session",
            "history_path": "runs/01/sessions/test-session/complete_history.jsonl",
            "history_sha256": history_sha256,
        }
        for case in CASES
    ]
    (tmp_path / "completion_evaluation_results.json").write_text(json.dumps({
        "benchmark": "completion-evaluation", "model_base_url": config.model.base_url,
        "results": rows,
    }))
    report = run_completion_evaluation_benchmark(output_dir=tmp_path, config=config)
    assert report["complete"] is True
    assert report["passed"] == len(CASES)
    assert report["completed"] == len(CASES)
    assert report["results"] == rows


def test_duplicate_checkpoint_case_fails_closed(tmp_path, make_config):
    import json
    import pytest
    from swaag.benchmark.completion_evaluation import run_completion_evaluation_benchmark

    config = make_config()
    row = {
        "case_id": CASES[0].case_id, "passed": True, "error": "",
        "verification": {"passed": True, "checks": {"expected_complete": True}},
    }
    (tmp_path / "completion_evaluation_results.json").write_text(json.dumps({
        "benchmark": "completion-evaluation", "model_base_url": config.model.base_url,
        "results": [row, row],
    }))
    with pytest.raises(ValueError, match="duplicate case IDs"):
        run_completion_evaluation_benchmark(output_dir=tmp_path, config=config)


def test_checkpoint_cannot_claim_pass_when_a_verification_check_failed(tmp_path, make_config):
    import json
    import pytest
    from swaag.benchmark.completion_evaluation import run_completion_evaluation_benchmark

    config = make_config()
    rows = [
        {
            "case_id": case.case_id,
            "passed": True,
            "error": "",
            "verification": {"passed": True, "checks": {"expected_complete": False}},
            "model_calls": 0,
        }
        for case in CASES
    ]
    (tmp_path / "completion_evaluation_results.json").write_text(json.dumps({
        "benchmark": "completion-evaluation", "model_base_url": config.model.base_url,
        "results": rows,
    }))
    with pytest.raises(ValueError, match="invalid result"):
        run_completion_evaluation_benchmark(output_dir=tmp_path, config=config)


def test_checkpoint_cannot_claim_pass_without_model_completion_call(tmp_path, make_config):
    import json
    import pytest
    from swaag.benchmark.completion_evaluation import run_completion_evaluation_benchmark

    config = make_config()
    rows = [
        {
            "case_id": case.case_id,
            "passed": True,
            "error": "",
            "verification": {"passed": True, "checks": {"expected_complete": True}},
            "model_calls": 0,
        }
        for case in CASES
    ]
    (tmp_path / "completion_evaluation_results.json").write_text(json.dumps({
        "benchmark": "completion-evaluation", "model_base_url": config.model.base_url,
        "results": rows,
    }))
    with pytest.raises(ValueError, match="invalid result"):
        run_completion_evaluation_benchmark(output_dir=tmp_path, config=config)


def test_checkpoint_requires_hash_bound_history(tmp_path, make_config):
    import json, hashlib, pytest
    from swaag.benchmark.completion_evaluation import run_completion_evaluation_benchmark
    config = make_config()
    history_dir = tmp_path / "runs" / "x" / "sessions" / "s"
    history_dir.mkdir(parents=True)
    history_path = history_dir / "complete_history.jsonl"
    history_path.write_text(json.dumps({"type":"model_response_received","payload":{"kind":"not_completion_evaluation"}})+"\n")
    rows=[{"case_id":c.case_id,"passed":True,"error":"","verification":{"passed":True,"checks":{"expected_complete":True}},"model_calls":1,"session_id":"s","history_path":"runs/x/sessions/s/complete_history.jsonl","history_sha256":hashlib.sha256(history_path.read_bytes()).hexdigest()} for c in CASES]
    (tmp_path/"completion_evaluation_results.json").write_text(json.dumps({"benchmark":"completion-evaluation","model_base_url":config.model.base_url,"results":rows}))
    with pytest.raises(ValueError,match="model-call count does not match history"):
        run_completion_evaluation_benchmark(output_dir=tmp_path,config=config)


def test_completion_benchmark_uses_existing_durable_history_api(tmp_path, make_config):
    from swaag.runtime import AgentRuntime
    runtime = AgentRuntime(make_config(sessions__root=tmp_path / "sessions"), model_client=object())
    state = runtime.create_or_load_session()
    history_path = runtime.history.history_path(state.session_id)
    assert history_path.name == "complete_history.jsonl"
    assert history_path.parent.name == state.session_id
    assert not hasattr(runtime.history, "history_file")
