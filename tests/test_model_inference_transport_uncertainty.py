"""Never replay an uncertain model-completion POST after a transport failure.

Source-backed, new private-session controller regression only; no network or
provider effect. Metadata/tokenization retry behavior is tested separately.
"""
from __future__ import annotations

import requests
import pytest

from swaag.events import verify_event_integrity
from swaag.model import (
    model_inference_transport_effect_uncertain,
    model_service_unavailable,
    ModelStreamProtocolError,
    ModelBackendSlotAdmissionError,
    ModelClientError,
    ModelInferenceEffectUncertainError,
    LlamaCppClient,
)
from swaag.runtime import AgentRuntime
from swaag.types import CompletionResult
from tests.test_agent_action_loop import FakeModelClient, _action


def _response_503():
    r = requests.Response()
    r.status_code = 503
    return requests.HTTPError("Upstream model replied 503", response=r)


@pytest.mark.parametrize('failure', [
    requests.ReadTimeout('model streamed incomplete chunks then disconnected'),
    requests.Timeout('proxy stopped answering after original model POST'),
    requests.ConnectionError('socket closed during model inference'),
    _response_503(),
    ModelStreamProtocolError('provider SSE malformed or incomplete after post'),
    OSError('raw socket interrupted after model POST'),
    ValueError('unparseable late stream data'),
    ModelClientError('provider stream produced unusable JSON'),
    RuntimeError('client exception after dispatch'),
    TypeError('unexpected transport decoder failure'),
])
def test_transport_failure_after_possible_model_post_never_auto_replays_any_completion(make_config,tmp_path,failure):
    class PotentiallySentModel(FakeModelClient):
        def send_completion(self,payload,**kwargs):
            self.requests.append(payload)
            raise failure
    c=make_config(model__max_retries=3,model__context_limit=32000)
    c.sessions.root=tmp_path/'history'
    c.runtime.completion_evaluation_enabled=False
    client=PotentiallySentModel([])
    runtime=AgentRuntime(c,model_client=client)
    state=runtime.create_or_load_session()
    runtime._sleep=lambda _seconds: (_ for _ in ()).throw(AssertionError('uncertain inference retried'))
    expected = ModelInferenceEffectUncertainError if isinstance(failure, ValueError) else type(failure)
    with pytest.raises(expected) as raised:
        runtime.run_turn('Do not repeat an inference with an unverified outcome.',session_id=state.session_id)
    if isinstance(failure, ValueError):
        assert raised.value.__cause__ is failure
    assert len(client.requests)==1
    records=runtime.history.read_history(state.session_id)
    failures=[e.payload for e in records if e.event_type=='model_call_failed']
    assert len(failures)==1
    record=failures[0]
    assert record['error']=='model_inference_transport_effect_uncertain_no_retry'
    assert record['error_type']==type(failure).__name__
    assert record['model_http_request_sent']=='unknown'
    assert record['provider_effect_uncertain'] is True
    assert record['automatic_retry_suppressed'] is True
    assert record['completion_result_verified'] is False
    assert len([e for e in records if e.event_type=='model_request_sent'])==1
    assert not any(e.event_type in ('model_retry_scheduled','model_response_received','tool_called','retry') for e in records)
    prior=None
    for item in records:
        verify_event_integrity(item,prior);prior=item.hash
    fresh=AgentRuntime(c,model_client=PotentiallySentModel([]))
    again=fresh.history.read_history(state.session_id)
    assert [(e.sequence,e.hash) for e in records]==[(e.sequence,e.hash) for e in again]
    assert not fresh.client.requests


@pytest.mark.parametrize('events,expected',[
    ([{'error':'provider reported interrupted generation'}], 'Streamed completion failed'),
    ([{'choices':[{'index':0,'delta':{},'finish_reason':'stop'}]}], 'missing content'),
    ([{'choices':[{'index':0,'delta':{'content':''},'finish_reason':'stop'}]}], 'missing content'),
])
def test_actual_sse_response_after_model_http_send_fails_with_typed_no_replay_error(make_config,monkeypatch,events,expected):
    from tests.test_model_streaming import _ChatUsageResponse
    client=LlamaCppClient(make_config(model__base_url='https://inference.example/v1'))
    sent=[]
    def provider_post(url,**kwargs):
        sent.append(kwargs['json'])
        return _ChatUsageResponse(events)
    monkeypatch.setattr('swaag.model.requests.post',provider_post)
    with pytest.raises(ModelStreamProtocolError,match=expected) as captured:
        client._send_completion({'messages':[{'role':'user','content':'Test missing valid completion'}]})
    assert len(sent)==1
    assert captured.value.network_request_sent is True
    assert model_inference_transport_effect_uncertain(captured.value) is True
    assert not model_service_unavailable(captured.value)


def test_safe_preconnect_timeout_is_classified_separately_from_possible_sent_model_request():
    before_connection=requests.ConnectTimeout('connection never established')
    assert model_inference_transport_effect_uncertain(before_connection) is False
    assert model_service_unavailable(before_connection) is True
    assert model_inference_transport_effect_uncertain(requests.ReadTimeout('after send')) is True
    assert model_service_unavailable(requests.ReadTimeout('generic metadata request')) is True
    assert model_inference_transport_effect_uncertain(_response_503()) is True
    assert model_inference_transport_effect_uncertain(
        ModelBackendSlotAdmissionError('denied before provider')) is False
    assert model_inference_transport_effect_uncertain(
        UnicodeDecodeError('utf-8',b'\xff',0,1,'bad UTF-8')) is True


def test_connect_timeout_still_uses_bounded_retry_to_recover_safe_preconnection(make_config,tmp_path):
    class ConnectionModel(FakeModelClient):
        def __init__(self):
            super().__init__([])
            self.connection_attempts=0
        def send_completion(self,payload,**kwargs):
            self.requests.append(payload)
            self.connection_attempts+=1
            if self.connection_attempts==1:
                raise requests.ConnectTimeout('connection was not established')
            text=_action(message='Recovered only after a safe connection retry.')
            return CompletionResult(
                text=text, raw_request=payload,
                raw_response={'content':text}, prompt_tokens=None,
                completion_tokens=None, finish_reason='stop',
            )
    c=make_config(model__max_retries=2,model__context_limit=32000)
    c.sessions.root=tmp_path/'history'
    c.runtime.completion_evaluation_enabled=False
    client=ConnectionModel();runtime=AgentRuntime(c,model_client=client)
    runtime._sleep=lambda _seconds:None
    state=runtime.create_or_load_session()
    turn=runtime.run_turn('Recover only when the connection was never established.',session_id=state.session_id)
    assert 'Recovered only after' in turn.assistant_text
    assert client.connection_attempts==2 and len(client.requests)==2
    events=runtime.history.read_history(state.session_id)
    assert len([e for e in events if e.event_type=='model_request_sent'])==2
    assert any(e.event_type=='retry' and e.payload.get('operation')=='model_unavailable' for e in events)
    assert any(e.event_type=='model_response_received' for e in events)
    assert not any(e.event_type=='model_call_failed' for e in events)
    retry=next(e for e in events if e.event_type=="retry")
    assert retry.payload["model_http_request_sent"] is False
    assert retry.payload["dispatch_attempt"] == 1
    assert not runtime.history.has_unresolved_model_request(state.session_id)


def test_model_tokenization_readonly_transport_classifier_retains_safe_metadata_retries():
    # The controller selects a different classifier for read-only metadata.
    assert model_service_unavailable(requests.Timeout('idempotent tokenization'))
    assert model_service_unavailable(requests.ConnectionError('idempotent props query'))


@pytest.mark.parametrize("fast_stage", [True, False])
@pytest.mark.parametrize("failure_factory", [
    lambda: ModelInferenceEffectUncertainError("provider outcome unknown"),
    lambda: ModelStreamProtocolError("incomplete original stream"),
    lambda: requests.ReadTimeout("original POST timed out"),
    lambda: ModelBackendSlotAdmissionError("explicit admission refusal"),
    lambda: RuntimeError("unclassified client failure after dispatch"),
    lambda: TypeError("unexpected client decoder failure after dispatch"),
], ids=["uncertain", "incomplete_stream", "read_timeout", "admission_refusal",
        "unclassified_runtime", "unclassified_type"])
def test_foreground_never_falls_back_or_reconnects_after_unverified_model_effect(
        make_config, fast_stage, failure_factory):
    from swaag.communication import CommunicationService
    from tests.test_fast_foreground_reply import setup, fast
    failure = failure_factory()
    def fail(_payload):
        raise failure
    service,runtime,client=setup(make_config,[
        fail, _action(message="Incorrect automatic retry"), fast("answer","Incorrect replay")
    ])
    runtime.config.communication.fast_initial_reply=fast_stage
    try:
        receipt=service._receive_orchestrator_message("Do not replay this original.",control_id="original_failure")
        with pytest.raises(type(failure)):
            service._process_orchestrator_receipt(receipt)
        assert len(client.requests)==1
        rows=runtime.history.read_history(receipt["session_id"])
        failed=[e for e in rows if e.event_type=="model_call_failed"]
        assert len(failed)==1
        assert failed[0].payload["terminal_control_ids"]==["original_failure"]
        assert not any(e.event_type in ("model_response_received","tool_called","turn_finished","assistant_progress") for e in rows)
        with pytest.raises(RuntimeError,match="automatic replay refused"):
            service._process_orchestrator_receipt(receipt)
        assert len(client.requests)==1
        # Independently reopened runtime with the same durable history.
        later_client=FakeModelClient([fast("answer","Incorrect replay after restart")])
        later_runtime=AgentRuntime(runtime.config,model_client=later_client)
        later_service=CommunicationService(later_runtime,orchestrator_runtime=later_runtime)
        try:
            with pytest.raises(RuntimeError,match="automatic replay refused"):
                later_service._process_orchestrator_receipt(receipt)
            assert not later_client.requests
            correction=later_service._receive_orchestrator_message(
                "Cancel the original task; do not repeat it.", control_id="later_correction")
            with pytest.raises(RuntimeError,match="automatic replay refused"):
                later_service._process_orchestrator_receipt(correction)
            assert not later_client.requests
            assert later_runtime.history.list_pending_control_messages(receipt["session_id"])
            state=later_runtime.history.rebuild_from_history(receipt["session_id"])
            with pytest.raises(ValueError,match="unverified|replay"):
                later_runtime.run_turn_in_session(state,receipt["message"],
                                                  user_control_id=receipt["control_id"])
            assert not later_client.requests
        finally:
            later_service.close()
    finally:
        service.close()


@pytest.mark.parametrize("entry", ["resume", "pending_controls"])
def test_direct_session_continuation_does_not_replay_recorded_uncertain_effect(make_config,entry):
    def fail(_payload):
        raise ModelInferenceEffectUncertainError("original delivery unknown")
    cfg=make_config(model__context_limit=32000,model__max_retries=0)
    original=FakeModelClient([fail])
    runtime=AgentRuntime(cfg,model_client=original)
    state=runtime.create_or_load_session()
    with pytest.raises(ModelInferenceEffectUncertainError):
        runtime.run_turn_in_session(state,"Original task with unverified delivery.")
    assert len(original.requests)==1
    fresh_client=FakeModelClient([_action(message="Incorrect resumed answer")])
    fresh=AgentRuntime(cfg,model_client=fresh_client)
    state=fresh.history.rebuild_from_history(state.session_id)
    before=[(e.sequence,e.hash) for e in fresh.history.read_history(state.session_id)]
    if entry=="pending_controls":
        fresh.history.enqueue_control_message(state.session_id,"Reconsider original task",source="test")
    with pytest.raises(ValueError,match="uncertain|unverified|replay"):
        if entry=="resume":
            fresh.resume_turn_in_session(state,"Original task with unverified delivery.")
        else:
            fresh.run_pending_controls_in_session(state)
    assert not fresh_client.requests
    assert [(e.sequence,e.hash) for e in fresh.history.read_history(state.session_id)]==before
    assert fresh.history.read_active_run(state.session_id) is None
    if entry=="pending_controls":
        assert len(fresh.history.list_pending_control_messages(state.session_id))==1
    # A separately authorized new session is not the failed original.
    independent=fresh.create_or_load_session()
    assert fresh.run_turn_in_session(independent,"Distinct permitted task.").assistant_text=="Incorrect resumed answer"
    assert len(fresh_client.requests)==1


@pytest.mark.parametrize("entry", ["resume", "pending_controls", "orchestrator"])
@pytest.mark.parametrize("wrong_attempt_response", [False, True])
def test_unpaired_original_model_dispatch_cannot_be_automatically_recovered(
        make_config, entry, wrong_attempt_response):
    from swaag.communication import CommunicationService
    from swaag.types import Message
    from tests.test_fast_foreground_reply import fast
    cfg=make_config(model__context_limit=32000,
                    communication__fast_initial_reply=True)
    seed=AgentRuntime(cfg,model_client=FakeModelClient([]))
    service=None
    objective="Original unpaired task."
    if entry=="orchestrator":
        service=CommunicationService(seed,orchestrator_runtime=seed)
        receipt=service._receive_orchestrator_message(objective,control_id="crashed_original")
        state=seed.history.rebuild_from_history(receipt["session_id"])
    else:
        state=seed.create_or_load_session()
        seed._record_message(state,Message(role="user",content=objective,created_at="fixture"))
    # Canonical write-ahead dispatch record from a process that may have
    # died after sending the original POST. No external request is made.
    seed.history.record_event(state,"model_request_sent",{
        "call_id":"original_crashed_call","kind":"agent_action","attempt":1,
        "prompt_mode":"standard","request":{"prompt":objective},"budget_report":{},
        "receipt_control_ids":["crashed_original"] if entry=="orchestrator" else [],
    })
    if wrong_attempt_response:
        seed.history.record_event(state,"model_response_received",{
            "call_id":"original_crashed_call","kind":"agent_action","attempt":2,
            "prompt_mode":"standard","completion":{"text":"different attempt"},
        })
    if service:service.close()
    if entry=="pending_controls":
        seed.history.enqueue_control_message(state.session_id,"Reconsider original",source="test")
    fresh_client=FakeModelClient([fast("answer","Wrong replay")] if entry=="orchestrator"
                                 else [_action(message="Wrong replay")])
    runtime=AgentRuntime(cfg,model_client=fresh_client)
    recovered=runtime.history.rebuild_from_history(state.session_id)
    before=[(e.sequence,e.hash) for e in runtime.history.read_history(state.session_id)]
    if entry=="orchestrator":
        service=CommunicationService(runtime,orchestrator_runtime=runtime)
        try:
            with pytest.raises((RuntimeError,ValueError),match="uncertain|unverified|replay"):
                service._process_orchestrator_receipt(receipt)
        finally:service.close()
    else:
        with pytest.raises(ValueError,match="uncertain|unverified|replay"):
            if entry=="resume":
                runtime.resume_turn_in_session(recovered,objective)
            else:runtime.run_pending_controls_in_session(recovered)
    assert not fresh_client.requests
    assert [(e.sequence,e.hash) for e in runtime.history.read_history(state.session_id)]==before
    assert runtime.history.read_active_run(state.session_id) is None


@pytest.mark.parametrize("resolution,expected_blocked", [
    ("matching_response",False), ("other_attempt",True),
    ("explicit_before_send",False), ("uncertain_then_response",True),
    ("coordinated_invalidation",False), ("wrong_invalidation",True),
    ("preempted_without_resolution",True),
])
def test_model_recovery_metadata_pairs_exact_attempts_and_preserves_known_outcomes(
        tmp_path, resolution, expected_blocked):
    from unittest.mock import patch
    from swaag.history import HistoryStore
    history=HistoryStore(tmp_path/"exact-recovery")
    state=history.create(config_fingerprint="fixture",model_base_url="http://fixture")
    common={"call_id":"call-one","kind":"agent_action","attempt":1,"prompt_mode":"standard"}
    history.record_event(state,"model_request_sent",{
        **common,"request":{"prompt":"retained exact original"},"budget_report":{}})
    if resolution in {"matching_response","other_attempt","uncertain_then_response"}:
        if resolution=="uncertain_then_response":
            history.record_event(state,"model_call_failed",{
                **common,"error":"unknown","error_type":"ModelInferenceEffectUncertainError",
                "model_http_request_sent":"unknown","automatic_retry_suppressed":True})
        history.record_event(state,"model_response_received",{
            **common,"attempt":2 if resolution=="other_attempt" else 1,
            "completion":{"text":"response"}})
    elif resolution=="explicit_before_send":
        history.record_event(state,"model_call_failed",{
            **common,"error":"before send","error_type":"ModelBackendSlotAdmissionError",
            "model_http_request_sent":False})
    else:
        preemption={"call_id":"call-one","kind":"agent_action",
                    "preemption_id":"preemption-one","request_sha256":"a"*64}
        history.record_event(state,"model_call_preempted",{**common,**preemption})
        if resolution!="preempted_without_resolution":
            history.record_event(state,"model_call_replay_invalidated",{
                **preemption,"request_sha256":"b"*64 if resolution=="wrong_invalidation" else "a"*64})
    assert history.has_unresolved_model_request(state.session_id) is expected_blocked
    # Active SQLite metadata projection and canonical JSONL fallback agree.
    with patch.object(history,"_sqlite_complete_through",return_value=0):
        with patch.object(history,"_ensure_session_indexed"):
            assert history.has_unresolved_model_request(state.session_id) is expected_blocked
