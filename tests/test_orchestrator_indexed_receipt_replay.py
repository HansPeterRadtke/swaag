"""Old/complete receipts must replay from indexed lifecycle events, not huge prompts."""
from __future__ import annotations

import pytest
from tests.test_fast_foreground_reply import setup, fast


def test_reconnect_replays_exact_answer_without_materializing_giant_journal(make_config,monkeypatch):
    service,runtime,client=setup(make_config,[fast('answer','I am SWAAG.')])
    try:
        receipt=service._receive_orchestrator_message('Who are you?',control_id='indexed_replay')
        original=service._process_orchestrator_receipt(receipt)
        assert original['answer']=='I am SWAAG.'
        monkeypatch.setattr(runtime.history,'read_history',lambda *a,**k: (_ for _ in ()).throw(
            AssertionError('All-event history materialization is prohibited for receipt replay')))
        result=service._process_orchestrator_receipt(receipt)
        assert result==original
        assert len(client.requests)==1
    finally:service.close()


def test_very_old_completed_receipt_replays_correct_reply_after_many_new_turns(make_config,monkeypatch):
    service,runtime,client=setup(make_config,[fast('answer',f'Answer {i}') for i in range(30)])
    try:
        first=service._receive_orchestrator_message('First question',control_id='very_old')
        service._process_orchestrator_receipt(first)
        for i in range(20):
            other=service._receive_orchestrator_message('Different question '+str(i),control_id=f'later_{i}')
            service._process_orchestrator_receipt(other)
        monkeypatch.setattr(runtime.history,'read_history',lambda *a,**k: (_ for _ in ()).throw(
            AssertionError('Do not materialize the full history to replay an older receipt')))
        assert service._process_orchestrator_receipt(first)['answer']=='Answer 0'
        assert len(client.requests)==21
    finally:service.close()


@pytest.mark.parametrize("failure_kind", ["metadata_terminal", "usage_terminal", "usage_response", "fast_failure"])
def test_booked_receipt_failure_survives_generic_runtime_reopen(make_config, failure_kind):
    """The original failure is authority, not the current model configuration."""
    from swaag.communication import CommunicationService
    from swaag.runtime import AgentRuntime
    from tests.test_agent_action_loop import FakeModelClient

    # These are the canonical event shapes written by the booked core. Use a
    # local history fixture, not an actual failed/denied provider replay.
    cfg = make_config(model__context_limit=32000,
                      communication__fast_initial_reply=True)
    seed_client = FakeModelClient([])
    seed_runtime = AgentRuntime(cfg, model_client=seed_client)
    seed_service = CommunicationService(seed_runtime, orchestrator_runtime=seed_runtime)
    try:
        receipt = seed_service._receive_orchestrator_message(
            "Original rejected request", control_id="booked_old_failure")
        state = seed_runtime.history.rebuild_from_history(receipt["session_id"])
        control = receipt["control_id"]
        if failure_kind.endswith("_terminal"):
            seed_runtime.history.record_event(state, "turn_started", {
                "turn_index": 1, "user_text": receipt["message"],
                "run_id": "original_booked_run",
            })
            seed_runtime.history.record_event(state, "turn_finished", {
                "turn_index": 1, "assistant_text": "", "tool_steps": 0,
                "budget_reports": [], "status": "failed",
                "termination_reason": "booked_" + failure_kind.split("_")[0] + "_failure",
                "terminal_control_ids": [control],
            })
        elif failure_kind == "usage_response":
            seed_runtime.history.record_event(state, "model_call_failed", {
                "call_id": "booked_original_call", "kind": "orchestrator_interaction",
                "prompt_mode": "lean", "attempt": 1, "error": "usage_prompt_count_mismatch",
                "error_type": "ModelQ4UsageError", "automatic_retry_suppressed": True,
                "provider_response_received": True, "model_http_request_sent": True,
                "completion_result_verified": False, "terminal_control_ids": [control],
            })
        else:
            seed_runtime.history.record_event(state, "orchestrator_interaction_unavailable", {
                "message": receipt["message"], "error": "booked metadata refused",
                "error_type": "ModelQ4MetadataError", "control_id": control,
                "booked_failure_no_replay": True,
            })
        assert not seed_client.requests
    finally:
        seed_service.close()

    # Reopen with a deliberately generic model fixture, and prove that even
    # a plausible successful response cannot revive the rejected receipt.
    assert not cfg.model.core_q4_required
    client = FakeModelClient([fast("answer", "Incorrectly repeated")])
    runtime = AgentRuntime(cfg, model_client=client)
    service = CommunicationService(runtime, orchestrator_runtime=runtime)
    try:
        assert service._orchestrator_state().session_id == receipt["session_id"]
        with pytest.raises(RuntimeError, match="automatic replay refused"):
            service._process_orchestrator_receipt(receipt)
        assert not client.requests
        assert any(x["control_id"] == control for x in
                   runtime.history.list_pending_control_messages(receipt["session_id"]))
        service._reject_recorded_booked_failure(runtime.history, receipt["session_id"],
                                                "other_receipt")
        later = service._receive_orchestrator_message("Later request", control_id="later_receipt")
        pending = runtime.history.list_pending_control_messages(receipt["session_id"])
        assert pending[0]["control_id"] == control
        with pytest.raises(RuntimeError, match="automatic replay refused"):
            service._process_orchestrator_receipt(later)
        assert not client.requests
    finally:
        service.close()


def test_exact_receipt_filter_matches_only_linked_failure_rows(tmp_path):
    from swaag.history import HistoryStore
    history = HistoryStore(tmp_path / "receipt-filter")
    state = history.create(config_fingerprint="fixture", model_base_url="http://fixture")
    base = {"call_id":"f", "kind":"orchestrator_interaction", "prompt_mode":"lean",
            "attempt":1, "error":"failed", "error_type":"ModelQ4UsageError"}
    expected = []
    for ids in (["receipt-extra"], ["receipt"], ["other", "receipt"],
                {"receipt":"wrong shape"}, "receipt", [1], ["another"]):
        event = history.record_event(state, "model_call_failed", {
            **base, "terminal_control_ids":ids})
        if isinstance(ids,list) and "receipt" in ids:
            expected.append(event.sequence)
    event = history.record_event(state, "orchestrator_interaction_unavailable", {
        "message":"fixture", "error":"failed", "error_type":"ModelQ4MetadataError",
        "control_id":"receipt"})
    expected.append(event.sequence)
    selected = tuple(("model_call_failed","orchestrator_interaction_unavailable"))
    def query():
        return [e.sequence for e in history.iter_history_reverse(
            state.session_id,event_types=selected,receipt_control_id="receipt")]
    assert query() == list(reversed(expected))
    # Exercise the fallback reader on the same canonical bytes; no mutation
    # or alternative authority is introduced.
    from unittest.mock import patch
    with patch.object(history, "_sqlite_complete_through", return_value=0):
        with patch.object(history, "_ensure_session_indexed"):
            assert query() == list(reversed(expected))


def test_unrelated_booked_failure_does_not_block_completed_receipt(make_config):
    service,runtime,client=setup(make_config,[fast("answer","Original answer")])
    try:
        receipt=service._receive_orchestrator_message("First",control_id="first_receipt")
        result=service._process_orchestrator_receipt(receipt)
        state=runtime.history.rebuild_from_history(receipt["session_id"])
        runtime.history.record_event(state,"orchestrator_interaction_unavailable",{
            "message":"other","error":"booked metadata refused",
            "error_type":"ModelQ4MetadataError","control_id":"different_receipt",
            "booked_failure_no_replay":True})
        assert service._process_orchestrator_receipt(receipt)==result
        assert len(client.requests)==1
    finally:
        service.close()
