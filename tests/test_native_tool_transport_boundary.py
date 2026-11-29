"""Real SSE parsing and durable fail-closed unnegotiated provider tool calls.

Model request was already sent in this scenario. No provider tool action is
performed, fabricated, retried, or incorrectly passed to JSON content tools.
"""
from __future__ import annotations

import hashlib
import json

import pytest

from swaag.model import LlamaCppClient, ModelNativeToolResponseUnsupported
from swaag.native_tool_protocol import NativeToolCallEvidence
from swaag.runtime import AgentRuntime
from swaag.events import verify_event_integrity
from tests.test_agent_action_loop import FakeModelClient
from tests.test_model_streaming import _ChatUsageResponse, _chat_chunk


def _fragment(index, *, call_id=None, name=None, arguments=None, kind=None):
    f={}
    if name is not None:f['name']=name
    if arguments is not None:f['arguments']=arguments
    call={'index':index,'function':f}
    if call_id is not None:call['id']=call_id
    if kind is not None:call['type']=kind
    return {'choices':[{'index':0,'delta':{'tool_calls':[call]},'finish_reason':None}]}


def test_actual_native_chat_sse_stream_preserves_provider_tool_id_and_args_but_does_not_execute(make_config,monkeypatch):
    client=LlamaCppClient(make_config(model__base_url='https://inference.example/v1'))
    original_id='call_provider_native_real_from_stream_09'
    response=_ChatUsageResponse([
        _fragment(0,call_id=original_id,name='calculator',arguments='{"expression":"'),
        _fragment(0,arguments='11 + 3"}'),
        {'choices':[{'index':0,'delta':{},'finish_reason':'tool_calls'}]},
        {'choices':[],'usage':{'prompt_tokens':40,'completion_tokens':13}},
    ])
    sent=[]
    def fake_post(url,**kwargs):
        sent.append(kwargs['json']);return response
    monkeypatch.setattr('swaag.model.requests.post',fake_post)
    with pytest.raises(ModelNativeToolResponseUnsupported,match='not enabled') as error:
        client._send_completion({'messages':[{'role':'user','content':'return selected tool'}],
                                 'response_format':{'type':'json_schema','json_schema':{'name':'schema'}}})
    assert len(sent)==1
    assert 'tools' not in sent[0], 'No native tool schema was ever offered'
    assert sent[0]['stream'] is True
    assert error.value.network_request_sent is True
    assert error.value.detail=='provider_tool_calls_without_native_action_contract'
    assert len(error.value.calls)==1
    assert error.value.native_prompt_tokens_reported==40
    assert error.value.native_completion_tokens_reported==13
    assert error.value.native_prompt_tokens_source=='usage.prompt_tokens'
    assert error.value.native_completion_tokens_source=='usage.completion_tokens'
    assert error.value.native_first_fragment_seconds is not None
    assert error.value.native_transport_elapsed_seconds is not None
    fragments=error.value.original_native_fragments
    assert len(fragments)==2
    assert fragments[0]['id']==original_id
    assert fragments[0]['function']['arguments']=='{"expression":"'
    assert fragments[1]['function']['arguments']=='11 + 3"}'
    actual=error.value.calls[0]
    assert actual.provider_call_id==original_id
    assert actual.index==0
    assert actual.function_name=='calculator'
    assert actual.argument_json=='{"expression":"11 + 3"}'
    assert actual.arguments=={'expression':'11 + 3'}
    assert actual.bounded_metadata()['argument_sha256']==hashlib.sha256(actual.argument_json.encode()).hexdigest()


@pytest.mark.parametrize('events,expected_kind',[
    ([_fragment(0,name='calculator',arguments='{}'),
      {'choices':[{'index':0,'delta':{},'finish_reason':'tool_calls'}]}],
      'incomplete_provider_native_tool_stream'),
    ([_fragment(0,call_id='call_valid',name='calculator',arguments='{"a":NaN}'),
      {'choices':[{'index':0,'delta':{},'finish_reason':'tool_calls'}]}],
      'incomplete_provider_native_tool_stream'),
    ([_fragment(0,call_id='call_ok',name='calculator',arguments='{}'),
      _fragment(0,call_id='call_other',arguments='{}')],
      'malformed_provider_native_tool_stream'),
    ([{'choices':[{'index':0,'delta':{},'finish_reason':'tool_calls'}]}],
      'provider_tool_calls_without_native_action_contract'),
])
def test_partial_conflicting_or_unlabeled_native_calls_fail_closed(make_config,monkeypatch,events,expected_kind):
    client=LlamaCppClient(make_config(model__base_url='https://inference.example/v1'))
    monkeypatch.setattr('swaag.model.requests.post',lambda *args,**kwargs:_ChatUsageResponse(events))
    with pytest.raises(ModelNativeToolResponseUnsupported) as error:
        client._send_completion({'messages':[{'role':'user','content':'x'}]})
    assert error.value.detail==expected_kind
    assert error.value.network_request_sent is True
    assert error.value.calls==()


def test_normal_json_text_containing_tool_calls_property_is_not_a_native_function_call(make_config,monkeypatch):
    import json
    result=json.dumps({'assistant_message':'done','tool_calls':[{'tool_name':'calculator','tool_input':{'expression':'11+3'}}]})
    client=LlamaCppClient(make_config(model__base_url='https://inference.example/v1'))
    monkeypatch.setattr('swaag.model.requests.post',lambda *a,**kw:_ChatUsageResponse([_chat_chunk(result,finish='stop')]))
    completion=client._send_completion({'messages':[{'role':'user','content':'x'}]})
    assert completion.text==result
    assert completion.finish_reason=='stop'


def test_runtime_records_actual_provider_generated_call_ids_and_disallows_retry_or_execution(make_config,tmp_path):
    original_arg='{"expression":"11+3"}'
    original=NativeToolCallEvidence(index=0,provider_call_id='call_immutable_native_stream_7',
        function_name='calculator',argument_json=original_arg,arguments={'expression':'11+3'})
    original_fragments=(
        {'index':0,'id':original.provider_call_id,'type':'function',
         'function':{'name':'calculator','arguments':'{"expression":"'}},
        {'index':0,'function':{'arguments':'11+3"}'}},
    )
    class NativeResponseClient(FakeModelClient):
        def send_completion(self,payload,**kwargs):
            self.requests.append(payload)
            raised=ModelNativeToolResponseUnsupported(calls=(original,))
            raised.original_native_fragments=original_fragments
            raise raised
    cfg=make_config(model__max_retries=4,model__context_limit=32000)
    cfg.sessions.root=tmp_path/'sessions'
    cfg.runtime.completion_evaluation_enabled=False
    provider=NativeResponseClient([])
    runtime=AgentRuntime(cfg,model_client=provider)
    session=runtime.create_or_load_session()
    with pytest.raises(ModelNativeToolResponseUnsupported):
        runtime.run_turn('Never execute a native function without an authorized provider adapter.',session_id=session.session_id)
    assert len(provider.requests)==1
    events=runtime.history.read_history(session.session_id)
    assert sum(e.event_type=='model_request_sent' for e in events)==1
    assert not any(e.event_type in ('tool_called','tool_result','model_response_received','model_retry_scheduled') for e in events)
    failures=[e.payload for e in events if e.event_type=='model_call_failed']
    assert len(failures)==1
    failure=failures[0]
    assert failure['model_http_request_sent'] is True
    assert failure['native_tool_dispatch_allowed'] is False
    assert failure['automatic_retry_suppressed'] is True
    assert failure['error_type']=='ModelNativeToolResponseUnsupported'
    assert failure['provider_native_prompt_tokens_reported'] is None
    assert failure['provider_native_completion_tokens_reported'] is None
    assert failure['provider_native_transport_elapsed_seconds'] is None
    assert failure['provider_native_tool_fragments']==list(original_fragments)
    assert failure['provider_native_tool_calls']==[{
        'index':0,'provider_call_id':original.provider_call_id,
        'function_name':'calculator','argument_json':original_arg,
        'argument_sha256':hashlib.sha256(original_arg.encode()).hexdigest(),
    }]
    prev=None
    for e in events:
        verify_event_integrity(e,prev);prev=e.hash
    again=AgentRuntime(cfg,model_client=NativeResponseClient([]))
    assert [(e.sequence,e.hash) for e in events]==[
        (e.sequence,e.hash) for e in again.history.read_history(session.session_id)]
