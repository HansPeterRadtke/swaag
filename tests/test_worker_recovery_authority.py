"""Private source-bound diagnostic of worker/canonical recovery agreement.

These fixture events are not live provider requests or actual preemptions.
"""
import pytest
from swaag.runtime import AgentRuntime
from swaag.workers import WorkerManager
from tests.test_workers import _ObjectiveClient


@pytest.mark.parametrize("disposition", ["invalidation", "replayed", "unresolved", "wrong_hash", "wrong_attempt"])
def test_worker_guard_matches_exact_coordinated_recovery(make_config, disposition):
    runtime=AgentRuntime(make_config(model__context_limit=32000), model_client=_ObjectiveClient())
    manager=WorkerManager(runtime,max_workers=1)
    worker=manager.create("Original source fixture.")
    try:
        state=runtime.history.rebuild_from_history(worker.session_id,write_projections=False)
        common={"call_id":"original-call","kind":"agent_action","attempt":1,"prompt_mode":"standard"}
        runtime.history.record_event(state,"model_request_sent",{
            **common,"request":{"prompt":"original"},"budget_report":{}})
        preempt={"call_id":"original-call","kind":"agent_action",
                 "preemption_id":"coordinated-cancel","request_sha256":"a"*64}
        runtime.history.record_event(state,"model_call_preempted",{**common,**preempt})
        if disposition in {"invalidation","wrong_hash"}:
            runtime.history.record_event(state,"model_call_replay_invalidated",{
                **preempt,"request_sha256":"b"*64 if disposition=="wrong_hash" else "a"*64})
        elif disposition=="replayed":
            runtime.history.record_event(state,"model_call_replayed",{**preempt,"request":{"prompt":"original"}})
            runtime.history.record_event(state,"model_request_sent",{
                **common,"attempt":2,"request":{"prompt":"original"},"budget_report":{}})
            runtime.history.record_event(state,"model_response_received",{
                **common,"attempt":2,"completion":{"text":"response"}})
        elif disposition=="wrong_attempt":
            runtime.history.record_event(state,"model_response_received",{
                **common,"attempt":2,"completion":{"text":"wrong attempt"}})
        before=[(e.sequence,e.hash) for e in runtime.history.read_history(worker.session_id)]
        allowed=disposition in {"invalidation","replayed"}
        assert runtime.history.has_unresolved_model_request(worker.session_id) is not allowed
        if allowed:
            manager._require_resumable_model_history(worker.session_id)
        else:
            with pytest.raises(ValueError,match="unverified|uncertain|replay"):
                manager._require_resumable_model_history(worker.session_id)
        assert before==[(e.sequence,e.hash) for e in runtime.history.read_history(worker.session_id)]
    finally:
        manager.shutdown(wait=True)


def test_new_direct_turn_cannot_clear_unverified_original_dispatch(make_config):
    from tests.test_agent_action_loop import FakeModelClient, _action

    cfg = make_config(model__context_limit=32000)
    seed = AgentRuntime(cfg, model_client=FakeModelClient([]))
    state = seed.create_or_load_session()
    seed.history.record_event(state, "model_request_sent", {
        "call_id": "unverified-original", "kind": "agent_action", "attempt": 1,
        "prompt_mode": "standard", "request": {"prompt": "original"}, "budget_report": {},
    })
    original = seed.history.history_path(state.session_id).read_bytes()
    client = FakeModelClient([_action(message="Must not dispatch into uncertain original")])
    reopened = AgentRuntime(cfg, model_client=client)
    with pytest.raises(ValueError, match="unverified|uncertain|replay"):
        reopened.run_turn("Reconsider the original", session_id=state.session_id)
    assert not client.requests
    assert seed.history.history_path(state.session_id).read_bytes() == original
    assert reopened.history.read_active_run(state.session_id) is None
