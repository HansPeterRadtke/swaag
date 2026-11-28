"""No native tool execution: only exact provider ID and durable event pairing."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json

import pytest

from swaag.events import create_event
from swaag.native_tool_protocol import (
    NativeToolCallAccumulator, NativeToolCallEvidence, NativeToolCallProtocolError,
)
from swaag.native_tool_messages import serialize_verified_native_tool_turn


def _provider_calls():
    parser=NativeToolCallAccumulator()
    parser.add({'choices':[{'index':0,'delta':{'tool_calls':[
        {'index':0,'id':'call_source_server_one','type':'function',
         'function':{'name':'calculator','arguments':'{"expression":"11+3"}'}},
        {'index':1,'id':'call_source_server_two','type':'function',
         'function':{'name':'python_source_structure','arguments':'{"path":"tests/test_native_tool_messages.py"}'}},
    ]}}]})
    return parser.finish()


def _history(calls=None, *, accepted=True, fail_case=None, output=None):
    calls=calls or _provider_calls()
    session='session_native_source_accepted_original'
    events=[]
    prev=None
    def append(kind,payload):
        nonlocal prev
        event=create_event(session_id=session,sequence=len(events)+1,event_type=kind,
                           payload=payload,prev_hash=prev)
        events.append(event);prev=event.hash
        return event
    original=append('model_response_received',{
        'kind':'action','prompt_mode':'standard','attempt':1,
        'completion':{'text':'provider model returned actual native function calls'},
        'native_tool_action_accepted':accepted,
        'provider_native_tool_calls':[x.bounded_metadata() for x in calls],
    })
    called={}
    for call in calls:
        args=call.arguments
        if fail_case=='wrong_input' and call.index==0:
            args={'expression':'13+13'}
        called[call.provider_call_id]=append('tool_called',{
            'tool_name':call.function_name,'tool_input':args,
            'provider_call_id':call.provider_call_id,
            'provider_response_event_hash':original.hash,
        })
    for call in reversed(calls):
        payload={
            'tool_name':call.function_name,
            'raw_input':call.arguments,
            'validated_input':call.arguments,
            'output': ({'result':14} if call.function_name=='calculator'
                       else {'source_file':'sample','tests':2}),
            'provider_call_id':call.provider_call_id,
            'provider_response_event_hash':original.hash,
            'provider_tool_called_event_hash':called[call.provider_call_id].hash,
        }
        if fail_case=='wrong_result_call' and call.index==0:
            payload['provider_tool_called_event_hash']='0'*64
        if fail_case=='wrong_result_name' and call.index==0:
            payload['tool_name']='fake_tool'
        if fail_case=='nan_result' and call.index==0:
            payload['output']={'result':float('nan')}
        if output is not None and call.index==0:
            payload['output']=output
        append('tool_result',payload)
    return calls,events,original


def _assemble(calls,events,original,*,allowed=None,max_output=100_000,max_events=4096):
    return serialize_verified_native_tool_turn(calls,events,
        original_provider_response_event_hash=original.hash,
        permitted_function_names=(allowed if allowed is not None else frozenset(
            {'calculator','python_source_structure'})),
        max_tool_result_chars=max_output,
        max_original_events=max_events,
    )


def test_real_hash_linked_source_event_array_serializes_native_assistant_and_exact_provider_tool_messages():
    calls,events,original=_history()
    result=_assemble(calls,events,original)
    assert result.source_session_id==original.session_id
    assert result.original_provider_response_event_hash==original.hash
    assert len(result.messages)==3
    assistant,*tools=result.messages
    assert assistant['role']=='assistant'
    assert assistant['content'] is None
    assert [x['id'] for x in assistant['tool_calls']]==[
        'call_source_server_one','call_source_server_two']
    assert assistant['tool_calls'][0]['function']['arguments']==calls[0].argument_json
    assert assistant['tool_calls'][1]['function']['arguments']==calls[1].argument_json
    assert [x['role'] for x in tools]==['tool','tool']
    assert [x['tool_call_id'] for x in tools]==[
        'call_source_server_one','call_source_server_two']
    assert json.loads(tools[0]['content'])=={'result':14}
    assert json.loads(tools[1]['content'])=={'source_file':'sample','tests':2}
    # Original results were completed in the opposite order, yet the
    # reconstructed native stream deterministically follows provider indices.
    assert events[-1].payload['provider_call_id']=='call_source_server_one'
    assert result.source_references[0]['source_tool_result_hash']==events[-1].hash
    assert result.source_references[0]['source_provider_response_event_hash']==original.hash
    assert result.source_references[0]['original_argument_sha256']==hashlib.sha256(calls[0].argument_json.encode()).hexdigest()
    assert result.source_references[0]['model_visible_tool_result_sha256']==hashlib.sha256(tools[0]['content'].encode()).hexdigest()


def test_default_current_swaag_json_schema_response_cannot_be_used_as_native_provider_call():
    calls,events,original=_history(accepted=False)
    with pytest.raises(NativeToolCallProtocolError,match='not separately accepted'):
        _assemble(calls,events,original)


def test_unauthorized_tool_identity_rejected_before_any_native_tool_message():
    calls,events,original=_history()
    with pytest.raises(NativeToolCallProtocolError,match='Unpermitted'):
        _assemble(calls,events,original,allowed=frozenset({'calculator'}))
    with pytest.raises(NativeToolCallProtocolError,match='catalog'):
        _assemble(calls,events,original,allowed=frozenset())


@pytest.mark.parametrize('fail_case', ['wrong_input','wrong_result_call','wrong_result_name','nan_result'])
def test_wrong_source_tool_result_never_produces_native_provider_messages(fail_case):
    calls,events,original=_history(fail_case=fail_case)
    with pytest.raises(NativeToolCallProtocolError):
        _assemble(calls,events,original)


def test_tampered_historical_event_cannot_be_admitted_even_with_matching_call_ids():
    calls,events,original=_history()
    events[-1].payload['output']={'result':100000}
    with pytest.raises(Exception,match='hash|Hash'):
        _assemble(calls,events,original)


def test_missing_or_duplicated_original_tool_receipts_rejected():
    calls,events,original=_history()
    with pytest.raises(NativeToolCallProtocolError,match='one completed'):
        _assemble(calls,events[:-1],original)
    # Re-sequence a duplicate into another hash-valid source event: the
    # structural duplicate must still be refused, not overwritten.
    prev=events[-1]
    duplicate=create_event(session_id=prev.session_id,sequence=prev.sequence+1,
        event_type='tool_result',payload=deepcopy(prev.payload),prev_hash=prev.hash)
    with pytest.raises(NativeToolCallProtocolError,match='repeated'):
        _assemble(calls,events+[duplicate],original)


def test_wrong_original_provider_response_id_or_source_claim_is_rejected():
    calls,events,original=_history()
    with pytest.raises(NativeToolCallProtocolError,match='No exact original'):
        serialize_verified_native_tool_turn(calls,events,
            original_provider_response_event_hash='a'*64,
            permitted_function_names=frozenset({'calculator','python_source_structure'}))
    altered=deepcopy(calls)
    altered=(NativeToolCallEvidence(index=0,provider_call_id=calls[0].provider_call_id,
        function_name='calculator',argument_json='{"expression":"13+1"}',
        arguments={'expression':'13+1'}),calls[1])
    with pytest.raises(NativeToolCallProtocolError,match='differ'):
        _assemble(altered,events,original)


def test_provider_argument_json_and_parsed_arguments_must_match_not_just_valid_hash():
    calls,events,original=_history()
    altered=(NativeToolCallEvidence(index=0,provider_call_id=calls[0].provider_call_id,
        function_name=calls[0].function_name,argument_json=calls[0].argument_json,
        arguments={'expression':'not original'}),calls[1])
    with pytest.raises(NativeToolCallProtocolError):
        _assemble(altered,events,original)


def test_source_chain_invalid_sequence_or_mixed_sessions_or_max_event_count_rejects():
    calls,events,original=_history()
    with pytest.raises(NativeToolCallProtocolError,match='exceeds bound'):
        _assemble(calls,events,original,max_events=3)
    wrong=deepcopy(events)
    wrong[2].session_id='session_not_this_original'
    with pytest.raises(NativeToolCallProtocolError,match='Mixed session'):
        _assemble(calls,wrong,original)
    wrong=deepcopy(events)
    wrong[2].sequence=999
    with pytest.raises(NativeToolCallProtocolError,match='missing/reordered'):
        _assemble(calls,wrong,original)


def test_native_tool_result_larger_than_bound_is_not_silently_truncated():
    calls,events,original=_history(output={'large':'x'*1000})
    with pytest.raises(NativeToolCallProtocolError,match='too large'):
        _assemble(calls,events,original,max_output=100)
    result=_assemble(calls,events,original,max_output=5000)
    assert json.loads(result.messages[1]['content'])=={'large':'x'*1000}


def test_native_result_unicode_is_preserved_in_json_without_illegal_nonfinite_values():
    calls,events,original=_history(output={'greeting':'Grüße 東京','value':42})
    result=_assemble(calls,events,original)
    assert json.loads(result.messages[1]['content'])=={'greeting':'Grüße 東京','value':42}
    assert 'Grüße' not in result.messages[1]['content']  # canonical ASCII transport only


def test_unbounded_original_event_iterable_is_rejected_before_materializing_all_events():
    calls,events,original=_history()
    pulled=[0]
    def unlimited_events():
        while True:
            pulled[0]+=1
            yield events[(pulled[0]-1)%len(events)]
    with pytest.raises(NativeToolCallProtocolError,match='exceeds bound'):
        _assemble(calls,unlimited_events(),original,max_events=8)
    assert pulled[0]==9


def test_manually_forged_bad_provider_ids_or_function_names_cannot_be_serialized():
    calls,events,original=_history()
    forged_id=NativeToolCallEvidence(index=0,provider_call_id='call fake with spaces',
        function_name='calculator',argument_json=calls[0].argument_json,
        arguments=calls[0].arguments)
    with pytest.raises(NativeToolCallProtocolError):
        _assemble((forged_id,calls[1]),events,original)
    forged_name=NativeToolCallEvidence(index=0,provider_call_id=calls[0].provider_call_id,
        function_name='calculator; fake',argument_json=calls[0].argument_json,
        arguments=calls[0].arguments)
    with pytest.raises(NativeToolCallProtocolError):
        _assemble((forged_name,calls[1]),events,original)


def test_native_tool_output_does_not_create_provider_call_or_execute_any_tool():
    calls,events,original=_history()
    result=_assemble(calls,events,original)
    assert len(result.messages)==1+len(calls)
    assert all('tool_call_id' in m for m in result.messages[1:])
    assert not hasattr(result,'dispatch')
    assert not hasattr(result,'send_completion')
