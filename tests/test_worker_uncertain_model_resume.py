"""A failed durable worker never replays a sent-but-unverified inference."""
from __future__ import annotations

import time

import pytest

from swaag.model import ModelInferenceEffectUncertainError
from swaag.runtime import AgentRuntime
from swaag.workers import WorkerManager
from tests.test_workers import _WorkerClient, _ObjectiveClient


class _UncertainAfterSend(_WorkerClient):
    """Local deterministic injected provider failure; no real network ever used."""
    def __init__(self):self.calls=0

    def send_completion(self,payload,**kwargs):
        self.calls+=1
        raise ModelInferenceEffectUncertainError('original provider delivery unknown')


def _failed_uncertain_worker(make_config):
    client=_UncertainAfterSend()
    runtime=AgentRuntime(make_config(model__context_limit=32_000,model__max_retries=0),model_client=client)
    manager=WorkerManager(runtime,max_workers=1)
    worker=manager.create('alpha objective')
    manager.start(worker.worker_id)
    latest=manager.wait(worker.worker_id,timeout_seconds=10)
    assert latest.status=='failed'
    events=runtime.history.read_history(worker.session_id)
    sent=[e for e in events if e.event_type=='model_request_sent']
    failures=[e for e in events if e.event_type=='model_call_failed']
    assert len(sent)==len(failures)==1 and client.calls==1
    assert failures[0].payload.get('provider_effect_uncertain') is True
    assert failures[0].payload.get('automatic_retry_suppressed') is True
    return runtime,manager,worker,client


def test_resume_failed_worker_with_uncertain_sent_model_is_denied(make_config):
    runtime,manager,worker,client=_failed_uncertain_worker(make_config)
    try:
        with pytest.raises(ValueError,match='uncertain|unverified|replay'):
            manager.resume(worker.worker_id)
        assert manager.store.get(worker.worker_id).status=='failed'
        assert client.calls==1
        assert len([e for e in runtime.history.read_history(worker.session_id) if e.event_type=='model_request_sent'])==1
    finally:
        manager.shutdown(wait=True)


def test_new_user_message_cannot_implicitly_replay_failed_worker(make_config):
    runtime,manager,worker,client=_failed_uncertain_worker(make_config)
    try:
        before=len(runtime.history.list_pending_control_messages(worker.session_id))
        with pytest.raises(ValueError,match='uncertain|unverified|replay'):
            manager.message(worker.worker_id,'New direction',resume_if_idle=True)
        assert len(runtime.history.list_pending_control_messages(worker.session_id))==before
        assert client.calls==1
        assert manager.store.get(worker.worker_id).status=='failed'
    finally:
        manager.shutdown(wait=True)


def test_orphan_with_unpaired_model_request_is_never_resumed(make_config):
    runtime=AgentRuntime(make_config(model__context_limit=32_000),model_client=_ObjectiveClient())
    manager=WorkerManager(runtime,max_workers=1)
    worker=manager.create('alpha objective')
    try:
        state=runtime.history.rebuild_from_history(worker.session_id,write_projections=False)
        runtime.history.record_event(state,'model_request_sent',{
            'call_id':'unverified-original-request','kind':'agent_action',
            'original_sending_status':'unknown_after_worker_process_exit',
            'attempt':1,'prompt_mode':'standard',
            'request':{'prompt':'original worker objective','n_predict':64},
            'budget_report':{},
        })
        manager.store.transition(worker.worker_id,'queued',expected={'created'},event_type='worker_queued')
        manager.store.transition(worker.worker_id,'working',expected={'queued'},increment_run_count=True,event_type='worker_started')
        recovered=manager.reconcile_orphans()
        assert any(x.worker_id==worker.worker_id and x.status=='failed' for x in recovered)
        with pytest.raises(ValueError,match='uncertain|unverified|replay'):
            manager.resume(worker.worker_id)
        assert manager.store.get(worker.worker_id).status=='failed'
    finally:
        manager.shutdown(wait=True)


def test_known_explicit_before_send_refusal_is_not_wrongly_classified_as_sent(make_config):
    runtime=AgentRuntime(make_config(model__context_limit=32_000),model_client=_ObjectiveClient())
    manager=WorkerManager(runtime,max_workers=1)
    worker=manager.create('alpha objective')
    try:
        state=runtime.history.rebuild_from_history(worker.session_id,write_projections=False)
        runtime.history.record_event(state,'model_request_sent',{
            'call_id':'pre-send-only','kind':'agent_action',
            'attempt':1,'prompt_mode':'standard',
            'request':{'prompt':'source-only before-send','n_predict':64},
            'budget_report':{},
        })
        runtime.history.record_event(state,'model_call_failed',{
            'call_id':'pre-send-only', 'kind':'agent_action',
            'error':'backend_slot_admission_refused_before_send',
            'error_type':'ModelBackendSlotAdmissionError',
            'attempt':1,'prompt_mode':'standard',
            'model_http_request_sent':False,
        })
        manager.store.transition(worker.worker_id,'failed',expected={'created'},event_type='worker_failed')
        # A proven no-send original does not require replay suppression.
        manager.resume(worker.worker_id)
        assert manager.store.get(worker.worker_id).status in {'queued','working','completed'}
    finally:
        manager.shutdown(wait=True)


def test_durable_pending_control_cannot_dispatch_uncertain_worker(make_config):
    runtime,manager,worker,client=_failed_uncertain_worker(make_config)
    try:
        runtime.history.enqueue_control_message(
            worker.session_id,'A different new request',source='worker_control'
        )
        with pytest.raises(ValueError,match='uncertain|unverified|replay'):
            manager.dispatch_pending_controls_for_session(worker.session_id)
        assert client.calls==1
        assert manager.store.get(worker.worker_id).status=='failed'
        assert len(runtime.history.list_pending_control_messages(worker.session_id))==1
    finally:
        manager.shutdown(wait=True)


def test_direct_queued_worker_reentry_is_fail_closed_even_without_resume_api(make_config):
    runtime,manager,worker,client=_failed_uncertain_worker(make_config)
    try:
        # An orphan supervisor or other process might update the durable
        # worker store directly, bypassing public `resume` and `message`.
        manager.store.transition(worker.worker_id,'queued',expected={'failed'},
                                 event_type='worker_resumed')
        manager._submit(worker.worker_id)
        with manager._futures_lock:
            future=manager._futures.get(worker.worker_id)
        if future is not None:future.result(timeout=10)
        final=manager.store.get(worker.worker_id)
        assert final.status=='failed'
        assert client.calls==1
        assert any(e.event_type=='worker_original_model_replay_blocked'
                   for e in manager.store.events(worker.worker_id))
    finally:
        manager.shutdown(wait=True)


def test_fresh_manager_rejects_durable_failed_original_from_previous_manager(make_config):
    """No cached Python object/caller state is required to recognize no-replay."""
    runtime,manager,worker,client=_failed_uncertain_worker(make_config)
    root=runtime.config.sessions.root
    manager.shutdown(wait=True)
    new_runtime=AgentRuntime(runtime.config,model_client=_ObjectiveClient())
    restarted=WorkerManager(new_runtime,max_workers=1)
    try:
        assert restarted.store.get(worker.worker_id).status=='failed'
        assert new_runtime.history.read_history(worker.session_id)
        with pytest.raises(ValueError,match='uncertain|unverified|replay'):
            restarted.resume(worker.worker_id)
        assert restarted.store.get(worker.worker_id).status=='failed'
        assert new_runtime.history.list_pending_control_messages(worker.session_id)==[]
        assert client.calls==1
    finally:
        restarted.shutdown(wait=True)


def test_response_for_other_call_id_does_not_discharge_unpaired_original(make_config):
    """Only an exactly correlated response can complete an original POST."""
    runtime=AgentRuntime(make_config(model__context_limit=32_000),model_client=_ObjectiveClient())
    manager=WorkerManager(runtime,max_workers=1)
    worker=manager.create('alpha objective')
    try:
        state=runtime.history.rebuild_from_history(worker.session_id,write_projections=False)
        runtime.history.record_event(state,'model_request_sent',{
            'call_id':'first_request_unpaired', 'kind':'agent_action',
            'attempt':1,'prompt_mode':'standard',
            'request':{'prompt':'first original','n_predict':64},'budget_report':{},
        })
        runtime.history.record_event(state,'model_response_received',{
            'call_id':'different_response_id', 'kind':'agent_action',
            'attempt':1, 'prompt_mode':'standard',
            'response':{'content':'not the first original'},
            'completion':{'content':'not the first original'},
        })
        manager.store.transition(worker.worker_id,'failed',expected={'created'},event_type='worker_failed')
        with pytest.raises(ValueError,match='uncertain|unverified|replay'):
            manager.resume(worker.worker_id)
        assert manager.store.get(worker.worker_id).status=='failed'
    finally:
        manager.shutdown(wait=True)
