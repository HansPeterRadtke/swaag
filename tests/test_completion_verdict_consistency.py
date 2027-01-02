"""A contradictory model completion verdict cannot authorize a final result.

This contract applies to EVERY current task, not source-audit filenames or
particular phrases. Model text remains exact and retrievable in history.
"""
from __future__ import annotations

import json

import pytest

from swaag.runtime import AgentRuntime
from tests.test_agent_action_loop import FakeModelClient, _action
from tests.test_completion_evaluation import _completed_action


@pytest.mark.parametrize("remaining_work", [
    ["No remaining work"],
    [""],
    ["Need exact source verification"],
    ["No remaining work", "Check one more fact"],
])
def test_nonempty_completion_remaining_work_is_never_success(
    make_config, tmp_path, remaining_work,
):
    config = make_config(model__context_limit=32000)
    config.sessions.root = tmp_path / "sessions"
    model = FakeModelClient([json.dumps({
        "complete": True,
        "reason": "My own answer says every requested task was finished.",
        "remaining_work": remaining_work,
    })])
    runtime = AgentRuntime(config, model_client=model)
    state = runtime.create_or_load_session()
    result = runtime._evaluate_completion(
        state, original_request="Verify the actual tool results before completion.",
        selected_action=_completed_action(), tool_results=[],
    )
    assert result["complete"] is False
    assert result["completion_claim_inconsistent"] is True
    assert result["model_claimed_complete"] is True
    assert result["model_reported_remaining_work"] == remaining_work
    assert len(result["remaining_work"]) == 1
    assert "Reassess" in result["remaining_work"][0]
    assert "Do not merely" in result["remaining_work"][0]
    assert result["model_reported_reason"] == "My own answer says every requested task was finished."
    assert "nonempty remaining_work" in result["reason"]
    recorded = runtime.history.read_history(state.session_id)
    evaluations = [r.payload for r in recorded if r.event_type == "completion_evaluated"]
    assert evaluations[-1]["complete"] is False
    model_responses = [r.payload for r in recorded if r.event_type == "model_response_received"]
    assert len(model_responses) == 1
    original = json.loads(model_responses[0]["completion"]["text"])
    assert original["remaining_work"] == remaining_work
    assert original["complete"] is True


@pytest.mark.parametrize("complete,remaining_work,expected", [
    (True, [], True),
    (False, [], False),
    (False, ["Do not claim verification."], False),
])
def test_consistent_completion_verdict_preserves_original_semantic_answer(
    make_config, tmp_path, complete, remaining_work, expected,
):
    config = make_config(model__context_limit=32000)
    config.sessions.root = tmp_path / "sessions"
    model = FakeModelClient([json.dumps({
        "complete": complete, "reason": "Evidence inspected.",
        "remaining_work": remaining_work,
    })])
    runtime = AgentRuntime(config, model_client=model)
    state = runtime.create_or_load_session()
    result = runtime._evaluate_completion(
        state, original_request="Summarize the evidence.",
        selected_action=_completed_action(), tool_results=[],
    )
    assert result["complete"] is expected
    assert result["completion_claim_inconsistent"] is False
    assert result["reason"] == "Evidence inspected."
    assert result["remaining_work"] == remaining_work


def test_one_responsibility_verdict_without_remaining_field_is_unchanged(make_config, tmp_path):
    config = make_config(model__max_semantic_responsibilities_per_call=1,
                         model__context_limit=32000)
    config.sessions.root = tmp_path / "sessions"
    runtime = AgentRuntime(config, model_client=FakeModelClient(['{"complete":true}']))
    state = runtime.create_or_load_session()
    result = runtime._evaluate_completion(
        state, original_request="Confirm the source.",
        selected_action=_completed_action(), tool_results=[],
    )
    assert result["complete"] is True
    assert result["completion_claim_inconsistent"] is False
    assert result["model_reported_remaining_work"] == []


def test_inconsistent_verdict_is_bounded_by_existing_action_retry_limit(make_config, tmp_path):
    """Same invalid reviewer verdict twice must end as incomplete, never success."""
    config = make_config(model__context_limit=32000,
                         runtime__completion_evaluation_enabled=True,
                         runtime__max_completion_rejections=2)
    config.sessions.root = tmp_path / "sessions"
    unsupported = json.dumps({
        "complete": True,
        "reason": "Everything was done, trust me.",
        "remaining_work": ["No remaining work"],
    })
    responses = [
        _action(message="I examined the source."), unsupported,
        _action(message="I examined the source again."), unsupported,
    ]
    model = FakeModelClient(responses)
    runtime = AgentRuntime(config, model_client=model)
    outcome = runtime.run_turn("Inspect the actual file and confirm its contents.")
    assert "task remains incomplete" in outcome.assistant_text.lower()
    assert len(model.requests) == 4
    events = runtime.history.read_history(outcome.session_id)
    rejected = [event.payload for event in events if event.event_type == "completion_rejected"]
    assert [row["attempt"] for row in rejected] == [1, 2]
    assert rejected[-1]["retry_budget_exhausted"] is True
    evaluated = [event.payload for event in events if event.event_type == "completion_evaluated"]
    assert len(evaluated) == 2
    assert all(row["completion_claim_inconsistent"] and not row["complete"] for row in evaluated)
    assert sum(event.event_type == "turn_finished" for event in events) == 1


def test_current_completion_prompt_explicitly_rejects_status_text_as_remaining_work(make_config):
    from swaag.prompts import PromptBuilder
    builder=PromptBuilder(make_config())
    assembly=builder.build_completion_evaluation_prompt(
        original_request="Count actual declarations and add them.",
        assistant_message="The count is verified.",
        status_json='{"importance":"normal"}',
    )
    text=assembly.prompt_text
    assert 'remaining_work' in text and 'JSON empty array [] exactly' in text
    assert '"No remaining work"' in text
    assert 'completed-work descriptions' in text
    assert "correct arithmetic result from wrong inputs" in text
    assert "Verify claimed numeric counts" in text
    assert "Count actual declarations and add them." in text
    assert assembly.kind == "completion_evaluation"


def test_explicit_write_file_requires_observed_write_even_if_reviewer_claims_success(make_config, tmp_path):
    """A semantic completion verdict cannot invent a missing file effect."""
    config = make_config(model__context_limit=32000)
    config.sessions.root = tmp_path / "sessions"
    model = FakeModelClient([json.dumps({
        "complete": True, "reason": "Done.", "remaining_work": [],
    })])
    runtime = AgentRuntime(config, model_client=model)
    state = runtime.create_or_load_session()
    result = runtime._evaluate_completion(
        state,
        original_request="Use write_file to create result.csv, then read_file to verify result.csv.",
        selected_action=_completed_action(), tool_results=[],
    )
    assert result["complete"] is False
    assert "write_file" in result["remaining_work"][0]


def test_explicit_write_file_does_not_accept_unrelated_successful_write(make_config, tmp_path):
    """A different successful file write must not satisfy the named target."""
    from swaag.types import ToolExecutionResult
    config = make_config(model__context_limit=32000)
    config.sessions.root = tmp_path / "sessions"
    model = FakeModelClient([json.dumps({
        "complete": True, "reason": "Done.", "remaining_work": [],
    })])
    runtime = AgentRuntime(config, model_client=model)
    state = runtime.create_or_load_session()
    result = runtime._evaluate_completion(
        state,
        original_request="Use write_file to create result.csv, then read_file to verify result.csv.",
        selected_action=_completed_action(),
        tool_results=[ToolExecutionResult(
            tool_name="write_file", output={"path": "unrelated.csv", "after_sha256": "0" * 64},
            display_text="Successfully wrote unrelated.csv",
        )],
    )
    assert result["complete"] is False
    assert "result.csv" in result["remaining_work"][0]


def test_explicit_write_file_accepts_matching_successful_write(make_config, tmp_path):
    """The target guard must not reject a matching successful write."""
    from swaag.types import ToolExecutionResult
    config = make_config(model__context_limit=32000)
    config.sessions.root = tmp_path / "sessions"
    model = FakeModelClient([json.dumps({
        "complete": True, "reason": "Done.", "remaining_work": [],
    })])
    runtime = AgentRuntime(config, model_client=model)
    state = runtime.create_or_load_session()
    result = runtime._evaluate_completion(
        state,
        original_request="Use write_file to create result.csv.",
        selected_action=_completed_action(),
        tool_results=[ToolExecutionResult(
            tool_name="write_file", output={"path": "result.csv", "after_sha256": "0" * 64},
            display_text="Successfully wrote result.csv",
        )],
    )
    assert result["complete"] is True


def test_incomplete_write_tool_result_cannot_prove_explicit_target(make_config, tmp_path):
    """An incomplete execution result must not become a successful write receipt."""
    from swaag.types import ToolExecutionResult
    config = make_config(model__context_limit=32000)
    config.sessions.root = tmp_path / "sessions"
    model = FakeModelClient([json.dumps({
        "complete": True, "reason": "Done.", "remaining_work": [],
    })])
    runtime = AgentRuntime(config, model_client=model)
    state = runtime.create_or_load_session()
    result = runtime._evaluate_completion(
        state,
        original_request="Use write_file to create result.csv, then read_file to verify result.csv.",
        selected_action=_completed_action(),
        tool_results=[ToolExecutionResult(
            tool_name="write_file", output={"path": "result.csv", "after_sha256": "0" * 64},
            display_text="Write was interrupted", completed=False,
        )],
    )
    assert result["complete"] is False
    assert "result.csv" in result["remaining_work"][0]


def test_explicit_readback_is_required_after_matching_write(make_config, tmp_path):
    """Writing the right target alone cannot prove a requested readback."""
    from swaag.types import ToolExecutionResult
    config = make_config(model__context_limit=32000)
    config.sessions.root = tmp_path / "sessions"
    model = FakeModelClient([json.dumps({
        "complete": True, "reason": "Done.", "remaining_work": [],
    })])
    runtime = AgentRuntime(config, model_client=model)
    state = runtime.create_or_load_session()
    result = runtime._evaluate_completion(
        state,
        original_request="Use write_file to create result.csv, then read_file to verify result.csv.",
        selected_action=_completed_action(),
        tool_results=[ToolExecutionResult(
            tool_name="write_file", output={"path": "result.csv", "after_sha256": "0" * 64},
            display_text="Successfully wrote result.csv",
        )],
    )
    assert result["complete"] is False
    assert "read_file" in result["remaining_work"][0]


def test_explicit_readback_accepts_matching_write_and_read(make_config, tmp_path):
    """Both completed tool effects permit the independent model verdict."""
    from swaag.types import ToolExecutionResult
    config = make_config(model__context_limit=32000)
    config.sessions.root = tmp_path / "sessions"
    model = FakeModelClient([json.dumps({
        "complete": True, "reason": "Done.", "remaining_work": [],
    })])
    runtime = AgentRuntime(config, model_client=model)
    state = runtime.create_or_load_session()
    result = runtime._evaluate_completion(
        state,
        original_request="Use write_file to create result.csv, then read_file to verify result.csv.",
        selected_action=_completed_action(),
        tool_results=[
            ToolExecutionResult(tool_name="write_file", output={"path": "result.csv"},
                                display_text="Wrote result.csv"),
            ToolExecutionResult(tool_name="read_file", output={"path": "result.csv", "content": "ok"},
                                display_text="Read result.csv"),
        ],
    )
    assert result["complete"] is True


def test_readback_before_write_does_not_verify_new_file(make_config, tmp_path):
    """An earlier read cannot verify bytes written afterward."""
    from swaag.types import ToolExecutionResult
    config = make_config(model__context_limit=32000)
    config.sessions.root = tmp_path / "sessions"
    model = FakeModelClient([json.dumps({
        "complete": True, "reason": "Done.", "remaining_work": [],
    })])
    runtime = AgentRuntime(config, model_client=model)
    state = runtime.create_or_load_session()
    result = runtime._evaluate_completion(
        state,
        original_request="Use write_file to create result.csv, then read_file to verify result.csv.",
        selected_action=_completed_action(),
        tool_results=[
            ToolExecutionResult(tool_name="read_file", output={"path": "result.csv", "content": "old"},
                                display_text="Read old result.csv"),
            ToolExecutionResult(tool_name="write_file", output={"path": "result.csv"},
                                display_text="Wrote new result.csv"),
        ],
    )
    assert result["complete"] is False
    assert "read_file" in result["remaining_work"][0]


def test_explicit_relative_target_matches_resolved_absolute_write(make_config, tmp_path):
    """The real write_file tool returns a resolved absolute path."""
    from swaag.types import ToolExecutionResult
    config = make_config(model__context_limit=32000)
    config.sessions.root = tmp_path / "sessions"
    model = FakeModelClient([json.dumps({"complete": True, "reason": "Done.", "remaining_work": []})])
    runtime = AgentRuntime(config, model_client=model)
    state = runtime.create_or_load_session()
    result = runtime._evaluate_completion(
        state,
        original_request="Use write_file to create result.csv.",
        selected_action=_completed_action(),
        tool_results=[ToolExecutionResult(
            tool_name="write_file", output={"path": str(tmp_path / "result.csv")},
            display_text="Wrote result.csv",
        )],
    )
    assert result["complete"] is True


def test_readback_with_stale_text_does_not_verify_written_bytes(make_config, tmp_path):
    """A later read of the right path is not proof if bytes differ."""
    from swaag.types import ToolExecutionResult
    from swaag.utils import sha256_text
    config = make_config(model__context_limit=32000)
    config.sessions.root = tmp_path / "sessions"
    model = FakeModelClient([json.dumps({"complete": True, "reason": "Done.", "remaining_work": []})])
    runtime = AgentRuntime(config, model_client=model)
    state = runtime.create_or_load_session()
    result = runtime._evaluate_completion(
        state,
        original_request="Use write_file to create result.csv, then read_file to verify result.csv.",
        selected_action=_completed_action(),
        tool_results=[
            ToolExecutionResult(tool_name="write_file", output={"path": "result.csv", "after_sha256": sha256_text("new\n")}, display_text="Wrote"),
            ToolExecutionResult(tool_name="read_file", output={"path": "result.csv", "text": "old\n"}, display_text="Read"),
        ],
    )
    assert result["complete"] is False
    assert "read_file" in result["remaining_work"][0]


def test_readback_with_matching_digest_verifies_written_bytes(make_config, tmp_path):
    from swaag.types import ToolExecutionResult
    from swaag.utils import sha256_text
    config = make_config(model__context_limit=32000)
    config.sessions.root = tmp_path / "sessions"
    model = FakeModelClient([json.dumps({"complete": True, "reason": "Done.", "remaining_work": []})])
    runtime = AgentRuntime(config, model_client=model)
    state = runtime.create_or_load_session()
    result = runtime._evaluate_completion(
        state,
        original_request="Use write_file to create result.csv, then read_file to verify result.csv.",
        selected_action=_completed_action(),
        tool_results=[
            ToolExecutionResult(tool_name="write_file", output={"path": "result.csv", "after_sha256": sha256_text("new\n")}, display_text="Wrote"),
            ToolExecutionResult(tool_name="read_file", output={"path": "result.csv", "text": "new\n"}, display_text="Read"),
        ],
    )
    assert result["complete"] is True


def test_readback_of_unrelated_file_does_not_verify_unnamed_write(make_config, tmp_path):
    """Without a parsed target, readback must still match the latest write path."""
    from swaag.types import ToolExecutionResult
    config = make_config(model__context_limit=32000)
    config.sessions.root = tmp_path / "sessions"
    model = FakeModelClient([json.dumps({"complete": True, "reason": "Done.", "remaining_work": []})])
    runtime = AgentRuntime(config, model_client=model)
    state = runtime.create_or_load_session()
    result = runtime._evaluate_completion(
        state,
        original_request="Use write_file for the output, then read_file to verify it.",
        selected_action=_completed_action(),
        tool_results=[
            ToolExecutionResult(tool_name="write_file", output={"path": "/workspace/output.csv"}, display_text="Wrote"),
            ToolExecutionResult(tool_name="read_file", output={"path": "/workspace/unrelated.csv", "text": "unrelated"}, display_text="Read"),
        ],
    )
    assert result["complete"] is False


def test_failed_latest_write_cannot_be_verified_by_readback(make_config, tmp_path):
    """An earlier good write is not evidence that a later failed overwrite succeeded."""
    from swaag.types import ToolExecutionResult
    config = make_config(model__context_limit=32000)
    config.sessions.root = tmp_path / "sessions"
    model = FakeModelClient([json.dumps({"complete": True, "reason": "Done.", "remaining_work": []})])
    runtime = AgentRuntime(config, model_client=model)
    state = runtime.create_or_load_session()
    result = runtime._evaluate_completion(
        state,
        original_request="Use write_file to create result.csv, then read_file to verify result.csv.",
        selected_action=_completed_action(),
        tool_results=[
            ToolExecutionResult(tool_name="write_file", output={"path": "result.csv"}, display_text="Wrote"),
            ToolExecutionResult(tool_name="write_file", output={"path": "result.csv", "error": "permission denied"}, display_text="Failed", completed=False),
            ToolExecutionResult(tool_name="read_file", output={"path": "result.csv", "text": "old"}, display_text="Read"),
        ],
    )
    assert result["complete"] is False
