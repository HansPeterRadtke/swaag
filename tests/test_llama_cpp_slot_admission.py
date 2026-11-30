"""Cooperative, bounded llama.cpp slot admission before any model HTTP POST.

No model or provider service is required. HTTP is local fake only; original
SWAAG histories, shared model leases and owner files are untouched.
"""
from __future__ import annotations

import threading
import time

import pytest
from swaag.model import LlamaCppClient, ModelBackendSlotAdmissionError
from swaag.preemption import ModelCallPreempted
from tests.test_supervision import local_backend
from tests.test_agent_action_loop import FakeModelClient
from swaag.runtime import AgentRuntime


def _client(make_config, url, *, wait=0.25, **overrides):
    return LlamaCppClient(make_config(
        model__base_url=url,
        model__llama_cpp_idle_slot_wait_seconds=wait,
        model__timeout_seconds=3,
        model__fail_safe_timeout_seconds=3,
        **overrides,
    ))


def test_busy_shared_single_slot_refuses_without_sending_a_model_request(make_config, local_backend):
    url, state, received_post, release = local_backend
    state['processing'] = True
    client = _client(make_config, url, wait=.23)
    t = time.monotonic()
    with pytest.raises(ModelBackendSlotAdmissionError, match='NOT sent') as error:
        client.send_completion({'prompt':'do not queue on occupied backend','n_predict':32})
    assert time.monotonic()-t < 2.8
    assert error.value.network_request_sent is False
    assert 'all_llama_cpp_slots_processing' in str(error.value)
    assert not received_post.is_set()
    assert not release.is_set()


def test_backend_slot_observation_outage_fails_closed_without_post(make_config, local_backend):
    url, state, received_post, release = local_backend
    state['telemetry_available'] = False
    client = _client(make_config, url, wait=.2)
    with pytest.raises(ModelBackendSlotAdmissionError, match='unverified') as exc:
        client.send_completion({'prompt':'no guessed fallback','n_predict':32})
    assert exc.value.network_request_sent is False
    assert not received_post.is_set()


def test_preemption_during_admission_stops_before_model_post(make_config, local_backend):
    url, state, received_post, _release = local_backend
    state['processing'] = True
    cancellation = threading.Event()
    client = _client(make_config, url, wait=1.2)
    trigger = threading.Timer(.15, cancellation.set)
    trigger.start()
    try:
        with pytest.raises(ModelCallPreempted, match='before any provider model request'):
            client.send_completion({'prompt':'cancel during preflight','n_predict':32},
                                   cancel_check=cancellation.is_set)
        assert not received_post.is_set()
    finally:
        trigger.cancel()


def test_idle_after_owned_bounded_wait_dispatches_exactly_one_request(make_config, local_backend):
    url, state, received_post, release = local_backend
    state['processing'] = True
    state['delay'] = .05
    client = _client(make_config, url, wait=2.0)
    observations=[]
    idle = threading.Timer(.12, lambda: state.update(processing=False))
    idle.start()
    try:
        reply = client.send_completion({'prompt':'allowed after idle verified','n_predict':32},
                                       progress_callback=observations.append)
        assert reply.text=='Grüße'
        assert received_post.is_set()
        assert any(x.get('backend_activity',{}).get('admission_phase')=='pre_dispatch_idle_observed'
                   and x['backend_activity']['model_http_request_sent'] is False
                   and x['backend_activity']['request_attribution']=='backend_only'
                   for x in observations)
    finally:
        idle.cancel()
        release.set()


def test_disabled_default_preserves_existing_direct_backend_dispatch(make_config, local_backend):
    url,state,received_post,release=local_backend
    state['processing']=True
    state['delay']=.03
    client=_client(make_config,url,wait=0)
    try:
        result=client.send_completion({'prompt':'default direct dispatch','n_predict':32})
        assert result.text=='Grüße'
        assert received_post.is_set()
    finally:release.set()


def test_unsupported_provider_opt_in_fails_before_model_network(make_config, local_backend):
    url,state,received_post,_release=local_backend
    client=_client(make_config,url,wait=.2,model__provider_name='other_openai_provider')
    with pytest.raises(ModelBackendSlotAdmissionError,match='requires a verified llama.cpp'):
        client.send_completion({'prompt':'unsupported backend','n_predict':32})
    assert not received_post.is_set()


@pytest.mark.parametrize('bad',[-10,-.1,1800.01,3600,float("nan"),float("inf")])
def test_unbounded_or_negative_admission_wait_is_rejected_by_config(bad):
    from swaag.config import load_config
    with pytest.raises(ValueError,match='model.llama_cpp_idle_slot_wait_seconds'):
        load_config(env={'SWAAG__MODEL__LLAMA_CPP_IDLE_SLOT_WAIT_SECONDS':str(bad)})


def test_backend_admission_refusal_is_durable_and_never_implicitly_retried(make_config,tmp_path):
    class RefuseBeforeSending(FakeModelClient):
        def send_completion(self,payload,**kwargs):
            self.requests.append(payload)  # model-facing construction is visible; no provider IO
            raise ModelBackendSlotAdmissionError('No verified idle slot; model HTTP request was NOT sent')

    client=RefuseBeforeSending([])
    cfg=make_config(model__max_retries=4,model__context_limit=32000)
    cfg.sessions.root=tmp_path/'sessions'
    cfg.runtime.completion_evaluation_enabled=False
    runtime=AgentRuntime(cfg,model_client=client)
    state=runtime.create_or_load_session()
    with pytest.raises(ModelBackendSlotAdmissionError,match='NOT sent'):
        runtime.run_turn('Inspect source when a permitted slot is available.',session_id=state.session_id)
    assert len(client.requests)==1, 'A rejected pre-dispatch request must not be automatically replayed'
    events=runtime.history.read_history(state.session_id)
    failures=[x.payload for x in events if x.event_type=='model_call_failed']
    assert len(failures)==1
    assert failures[0]['model_http_request_sent'] is False
    assert failures[0]['error']=='backend_slot_admission_refused_before_send'
    assert failures[0]['error_type']=='ModelBackendSlotAdmissionError'
    assert len([x for x in events if x.event_type=='model_request_sent'])==1
    assert not [x for x in events if x.event_type in {'model_response_received','model_retry_scheduled','tool_called'}]


def test_backend_telemetry_recovers_before_bounded_admission_deadline(make_config,local_backend):
    url,state,received_post,release=local_backend
    state['telemetry_available']=False
    state['delay']=.03
    client=_client(make_config,url,wait=2.5)
    repair=threading.Timer(.15,lambda:state.update(telemetry_available=True))
    repair.start()
    try:
        result=client.send_completion({'prompt':'verified recovery not blind fallback','n_predict':32})
        assert result.text=='Grüße'
        assert received_post.is_set()
    finally:
        repair.cancel()
        release.set()


@pytest.mark.parametrize('sample',[
    {'supported':True,'stale':False,'source':'llama.cpp:/slots','slots':[]},
    {'supported':True,'stale':True,'source':'llama.cpp:/slots','slots':[{'is_processing':False}]},
    {'supported':True,'stale':False,'source':'llama.cpp:/slots','slots':[{'is_processing':'false'}]},
    {'supported':True,'stale':False,'source':'vllm:/metrics','slots':[{'is_processing':False}]},
])
def test_unverified_backend_slot_shapes_never_authorize_dispatch(make_config,sample):
    class FixedMonitor:
        def snapshot(self):return sample
    client=LlamaCppClient(make_config(model__llama_cpp_idle_slot_wait_seconds=.11))
    with pytest.raises(ModelBackendSlotAdmissionError, match='unverified') as error:
        client._await_llama_cpp_slot_before_dispatch(FixedMonitor(),cancel_check=None,progress_callback=None)
    assert error.value.network_request_sent is False


def test_cancellation_lookup_error_never_falls_back_to_provider_post(make_config, local_backend):
    url,state,received_post,_release=local_backend
    state['processing']=False
    client=_client(make_config,url,wait=.3)
    def invalid_cancel_state():
        raise RuntimeError('unreadable current cancellation authority')
    with pytest.raises(ModelBackendSlotAdmissionError,match='Cancellation authority could not be verified') as error:
        client.send_completion({'prompt':'unknown cancellation must fail closed','n_predict':32},
                               cancel_check=invalid_cancel_state)
    assert error.value.network_request_sent is False
    assert not received_post.is_set()


def test_explicit_dispatch_guard_rechecks_before_each_actual_post(make_config, local_backend):
    url, state, received_post, release = local_backend
    state['processing'] = False
    state['delay'] = .02
    client = _client(make_config, url, wait=.5)
    calls = []
    cancelled = lambda: False

    def admit(cancel_check):
        assert cancel_check is cancelled
        calls.append(len(calls) + 1)
        if len(calls) == 2:
            raise ModelBackendSlotAdmissionError('Shared lease expired; model HTTP request was NOT sent')

    client.before_completion_dispatch = admit
    try:
        assert client.send_completion({'prompt':'first original','n_predict':32}, cancel_check=cancelled).text == 'Grüße'
        assert received_post.is_set()
        received_post.clear()
        state['processing'] = False
        with pytest.raises(ModelBackendSlotAdmissionError, match='lease expired'):
            client.send_completion({'prompt':'distinct second step','n_predict':32}, cancel_check=cancelled)
        assert calls == [1, 2]
        assert not received_post.is_set()
    finally:
        release.set()


def test_unexpected_external_admission_error_is_definitive_no_send(make_config, local_backend):
    url, state, received_post, _release = local_backend
    state['processing'] = False
    client = _client(make_config, url, wait=0)
    def unavailable(_cancel):
        raise RuntimeError('control-plane read failed')
    client.before_completion_dispatch = unavailable
    with pytest.raises(ModelBackendSlotAdmissionError, match='NOT sent') as exc:
        client.send_completion({'prompt':'never send','n_predict':32})
    assert exc.value.network_request_sent is False
    assert not received_post.is_set()
