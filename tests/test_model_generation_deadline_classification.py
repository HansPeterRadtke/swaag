"""Absolute generation deadline does not imply backend outage or safe retry.

Uses one local fake HTTP stream and a deterministic model client; neither
path sends an actual model request to a shared service.
"""
from __future__ import annotations

import time
import requests
import pytest

from swaag.model import ModelGenerationWallTimeout, model_service_unavailable, LlamaCppClient
from swaag.runtime import AgentRuntime
from tests.test_supervision import local_backend
from tests.test_agent_action_loop import FakeModelClient


def test_absolute_generation_deadline_has_distinct_type_and_not_service_outage():
    failure=ModelGenerationWallTimeout('model wall deadline exhausted')
    assert isinstance(failure, requests.ReadTimeout)
    assert failure.network_request_sent is True
    assert model_service_unavailable(failure) is False
    assert model_service_unavailable(requests.ReadTimeout('unresponsive service')) is True
    assert model_service_unavailable(requests.ConnectionError('connection refused')) is True


def test_actual_local_stream_that_never_finishes_triggers_absolute_generation_deadline(make_config,local_backend):
    url,state,entered,release=local_backend
    state.update(headers_first=True,stream_keepalives=True)
    client=LlamaCppClient(make_config(
        model__base_url=url,
        model__timeout_seconds=3,
        model__fail_safe_timeout_seconds=5,
        model__max_generation_wall_seconds=1.0,
        model__max_retries=0,
    ))
    started=time.monotonic()
    try:
        with pytest.raises(ModelGenerationWallTimeout,match='absolute 1.0s wall deadline'):
            client.send_completion({'prompt':'incomplete until absolute deadline','n_predict':128})
        assert entered.is_set()
        assert 0.8 <= time.monotonic()-started < 3.2
    finally:
        release.set()


def test_model_controller_does_not_replay_uncertain_partial_provider_generation(make_config,tmp_path):
    class DeadlineClient(FakeModelClient):
        def send_completion(self,payload,**kwargs):
            # A frozen model request exists; this represents a provider POST
            # that was already sent and may have uncommitted token progress.
            self.requests.append(payload)
            raise ModelGenerationWallTimeout('Generation exceeded absolute local deadline')

    cfg=make_config(model__max_retries=4,model__context_limit=32000)
    cfg.sessions.root=tmp_path/'sessions'
    cfg.runtime.completion_evaluation_enabled=False
    model=DeadlineClient([])
    runtime=AgentRuntime(cfg,model_client=model)
    state=runtime.create_or_load_session()
    with pytest.raises(ModelGenerationWallTimeout,match='absolute local deadline'):
        runtime.run_turn('Only evaluate a fresh authorized source request.',session_id=state.session_id)
    assert len(model.requests)==1
    events=runtime.history.read_history(state.session_id)
    failures=[e.payload for e in events if e.event_type=='model_call_failed']
    assert len(failures)==1
    assert failures[0]['error_type']=='ModelGenerationWallTimeout'
    assert failures[0]['error']=='model_generation_wall_deadline_exceeded'
    assert failures[0]['model_http_request_sent'] is True
    assert failures[0]['completion_result_verified'] is False
    assert failures[0]['automatic_retry_suppressed'] is True
    assert len([e for e in events if e.event_type=='model_request_sent'])==1
    assert not [e for e in events if e.event_type in ('model_retry_scheduled','model_response_received','tool_called')]
