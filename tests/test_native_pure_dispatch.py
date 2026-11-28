"""Actual PURE registry tool execution from synthetic native call provenance.

This is a model-FREE fixture, not evidence that the resident Qwen backend
generated or successfully completed an authorized native function call.
"""
from __future__ import annotations

import json

import pytest

from swaag.events import verify_event_integrity
from swaag.native_pure_dispatch import execute_verified_native_pure_tool_once
from swaag.native_tool_protocol import NativeToolCallAccumulator,NativeToolCallProtocolError
from swaag.runtime import AgentRuntime
from tests.test_agent_action_loop import FakeModelClient


def _call(identifier='call_original_provider_native_one', *, tool_name='calculator', expr='11 + 3', extra=False):
    a=NativeToolCallAccumulator()
    a.add({'choices':[{'index':0,'delta':{'tool_calls':[
        {'index':0,'id':identifier,'type':'function',
         'function':{'name':tool_name,'arguments':json.dumps(
             {'expression':expr,'unexpected':9} if extra else {'expression':expr})}}
    ]}}]})
    return a.finish()


def _fixture(make_config,tmp_path,*,tool_name='calculator',expr='11 + 3',
             accepted=True, model_sent=True,advertised=True,required_choice=True,
             schema_override=None,config_enabled=None,request_link_invalid=False,extra_input=False):
    c=make_config(
        tools__enabled=config_enabled or ['calculator'],
        tools__allow_side_effect_tools=False,
        tools__allow_stateful_tools=False,
        model__context_limit=32000,
    )
    c.sessions.root=tmp_path/'native-original-sessions'
    r=AgentRuntime(c,model_client=FakeModelClient([]))
    s=r.create_or_load_session()
    calls=_call(tool_name=tool_name,expr=expr,extra=extra_input)
    actual_schema=r.tools.get('calculator').input_schema
    request={
        'model':'frozen_synthetic_model_not_contacted',
        'messages':[{'role':'system','content':'Limited pure read-only function protocol test'},
                    {'role':'user','content':'Call only a permitted function once.'}],
        'tools':[{'type':'function','function':{
            'name':tool_name if advertised else 'different_tool',
            'description':'Read-only source test fixture',
            'parameters':actual_schema if schema_override is None else schema_override}}],
        'tool_choice':'required' if required_choice else 'auto',
    }
    req=r.history.record_event(s,'model_request_sent',{
        'call_id':'call_synthetic_request_id_1','kind':'action',
        'prompt_mode':'native_function','attempt':1,
        'request':request,'budget_report':{'input_tokens':20},
    })
    res=r.history.record_event(s,'model_response_received',{
        'call_id':'call_synthetic_request_id_1','kind':'action',
        'prompt_mode':'native_function','attempt':1,
        'completion':{'text':'Original synthetic accepted native response fixture'},
        'native_tool_action_accepted':accepted,
        'model_http_request_sent':model_sent,
        'native_provider_request_event_hash':('0'*64 if request_link_invalid else req.hash),
        'provider_native_tool_calls':[x.bounded_metadata() for x in calls],
    })
    return r,s,calls,req,res


def _execute(r,s,calls,accepted,*,opt_in=True,permit=None,cancel=None):
    return execute_verified_native_pure_tool_once(
        r,session_id=s.session_id,calls=calls,
        original_provider_response_event_hash=accepted.hash,
        permitted_function_names=permit if permit is not None else frozenset({'calculator'}),
        native_execution_opt_in=opt_in,cancel_check=(cancel if cancel is not None else lambda:False),
    )


def _source_events(r,session_id):
    ev=r.history.read_history(session_id)
    previous=None
    for entry in ev:
        verify_event_integrity(entry,previous);previous=entry.hash
    return ev


def test_actual_registered_calculator_runs_once_and_source_result_serializes_correct_native_ids(make_config,tmp_path):
    r,s,calls,req,accepted=_fixture(make_config,tmp_path)
    result=_execute(r,s,calls,accepted)
    assert len(result.messages)==2
    assert result.messages[0]['role']=='assistant'
    assert result.messages[0]['tool_calls']==[{
        'id':calls[0].provider_call_id,'type':'function',
        'function':{'name':'calculator','arguments':calls[0].argument_json},
    }]
    assert result.messages[1]['role']=='tool'
    assert result.messages[1]['tool_call_id']==calls[0].provider_call_id
    assert json.loads(result.messages[1]['content'])=={'expression':'11 + 3','result':14}
    ev=_source_events(r,s.session_id)
    called=[x for x in ev if x.event_type=='tool_called']
    completed=[x for x in ev if x.event_type=='tool_result']
    assert len(called)==len(completed)==1
    assert called[0].payload['provider_call_id']==calls[0].provider_call_id
    assert completed[0].payload['provider_tool_called_event_hash']==called[0].hash
    assert completed[0].payload['provider_response_event_hash']==accepted.hash
    assert result.source_references[0]['source_tool_result_hash']==completed[0].hash
    assert not [x for x in ev if x.event_type=='model_retry_scheduled']
    assert len([x for x in ev if x.event_type=='model_request_sent'])==1
    # A distinct read-only runtime reads the original history without running
    # the tool or contacting any provider.
    other=AgentRuntime(r.config,model_client=FakeModelClient([]))
    assert [(x.sequence,x.hash) for x in ev]==[(x.sequence,x.hash) for x in _source_events(other,s.session_id)]


def test_both_explicit_opt_in_and_configured_function_scope_are_mandatory(make_config,tmp_path):
    r,s,calls,_,accepted=_fixture(make_config,tmp_path)
    with pytest.raises(NativeToolCallProtocolError,match='opt-in'):
        _execute(r,s,calls,accepted,opt_in=False)
    with pytest.raises(NativeToolCallProtocolError,match='only registered PURE calculator'):
        _execute(r,s,calls,accepted,permit=frozenset({'other_tool'}))
    with pytest.raises(NativeToolCallProtocolError,match='Exactly one'):
        _execute(r,s,calls,accepted,permit=frozenset({'calculator','write_file'}))
    assert not [e for e in _source_events(r,s.session_id) if e.event_type=='tool_called']


def test_unchanged_tool_registry_denies_unconfigured_pure_tool(make_config,tmp_path):
    r,s,calls,_,accepted=_fixture(make_config,tmp_path,config_enabled=['read_file'])
    with pytest.raises(NativeToolCallProtocolError,match='denied by registered tool policy'):
        _execute(r,s,calls,accepted)
    assert not [e for e in _source_events(r,s.session_id) if e.event_type=='tool_called']


@pytest.mark.parametrize('issue,settings',[
    ('not_accepted',{'accepted':False}),('no_model_post',{'model_sent':False}),
    ('unadvertised',{'advertised':False}),('not_required',{'required_choice':False}),
    ('forged_parameters',{'schema_override':{'type':'object','additionalProperties':True}}),
])
def test_no_model_effect_without_proven_exact_request_offer_and_response(make_config,tmp_path,issue,settings):
    r,s,calls,_,accepted=_fixture(make_config,tmp_path,**settings)
    with pytest.raises(NativeToolCallProtocolError):
        _execute(r,s,calls,accepted)
    assert not [e for e in _source_events(r,s.session_id) if e.event_type=='tool_called']


def test_denied_native_request_cannot_run_even_if_native_event_looks_accepted(make_config,tmp_path):
    r,s,calls,request,accepted=_fixture(make_config,tmp_path,request_link_invalid=True)
    # Signed source event can still be semantically invalid: a hash-chain-valid
    # acceptance claim does not establish provider-request identity.
    with pytest.raises(NativeToolCallProtocolError,match='matching original model request'):
        _execute(r,s,calls,accepted)
    assert not [e for e in r.history.read_history(s.session_id) if e.event_type=='tool_called']


def test_same_original_provider_id_never_executes_twice_or_after_new_process_reconnect(make_config,tmp_path):
    r,s,calls,_,accepted=_fixture(make_config,tmp_path)
    _execute(r,s,calls,accepted)
    with pytest.raises(NativeToolCallProtocolError,match='already attempted'):
        _execute(r,s,calls,accepted)
    other=AgentRuntime(r.config,model_client=FakeModelClient([]))
    with pytest.raises(NativeToolCallProtocolError,match='already attempted'):
        _execute(other,s,calls,accepted)
    assert len([e for e in _source_events(r,s.session_id) if e.event_type=='tool_called'])==1


def test_cancellation_before_invocation_or_unknown_cancel_state_prevents_tool_execution(make_config,tmp_path):
    r,s,calls,_,accepted=_fixture(make_config,tmp_path)
    with pytest.raises(NativeToolCallProtocolError,match='canceled'):
        _execute(r,s,calls,accepted,cancel=lambda:True)
    def invalid_cancel():raise RuntimeError('unknown active turn owner')
    with pytest.raises(NativeToolCallProtocolError,match='could not be verified'):
        _execute(r,s,calls,accepted,cancel=invalid_cancel)
    with pytest.raises(NativeToolCallProtocolError,match='not a verified boolean'):
        _execute(r,s,calls,accepted,cancel=lambda:'yes')
    assert not [e for e in _source_events(r,s.session_id) if e.event_type=='tool_called']


def test_cancellation_after_durable_tool_start_is_recorded_as_error_and_never_replayed(make_config,tmp_path):
    r,s,calls,_,accepted=_fixture(make_config,tmp_path)
    def cancel_after_called():
        return any(e.event_type=='tool_called' for e in r.history.read_history(s.session_id))
    with pytest.raises(NativeToolCallProtocolError,match='execution failed'):
        _execute(r,s,calls,accepted,cancel=cancel_after_called)
    events=_source_events(r,s.session_id)
    assert sum(e.event_type=='tool_called' for e in events)==1
    assert sum(e.event_type=='tool_error' for e in events)==1
    assert not any(e.event_type=='tool_result' for e in events)
    with pytest.raises(NativeToolCallProtocolError,match='already attempted'):
        _execute(r,s,calls,accepted)


def test_failed_actual_calculator_execution_records_error_and_prevents_replay(make_config,tmp_path):
    r,s,calls,_,accepted=_fixture(make_config,tmp_path,expr='1 / 0')
    with pytest.raises(NativeToolCallProtocolError,match='execution failed'):
        _execute(r,s,calls,accepted)
    events=_source_events(r,s.session_id)
    assert sum(x.event_type=='tool_error' for x in events)==1
    assert sum(x.event_type=='tool_called' for x in events)==1
    assert not any(x.event_type=='tool_result' for x in events)
    with pytest.raises(NativeToolCallProtocolError,match='already attempted'):
        _execute(r,s,calls,accepted)


@pytest.mark.parametrize('expression',[
    '9**999999999','2**(3+3)','2**8**9','2**12**12',
    '2**(2**12)','1'*129,'10000000000000+1',
    '__import__("os").system("true")',
])
def test_unbounded_native_calculator_expressions_rejected_before_any_execution(make_config,tmp_path,expression):
    r,s,calls,_,accepted=_fixture(make_config,tmp_path,expr=expression)
    with pytest.raises(NativeToolCallProtocolError):
        _execute(r,s,calls,accepted)
    events=_source_events(r,s.session_id)
    assert not [e for e in events if e.event_type=='tool_called']


def test_extra_native_calculator_keys_are_denied_by_exact_schema_before_execution(make_config,tmp_path):
    # The source response itself is a valid, hash-linked origin for the
    # provider's *extra* argument. The tool schema must independently reject
    # the extra key instead of trusting the JSON caller or silently stripping.
    r,s,calls,_,accepted=_fixture(make_config,tmp_path,extra_input=True)
    with pytest.raises(NativeToolCallProtocolError,match='denied by registered tool policy or input schema'):
        _execute(r,s,calls,accepted)
    assert not [e for e in _source_events(r,s.session_id) if e.event_type=='tool_called']


def test_native_original_provider_request_response_call_id_must_match(make_config,tmp_path):
    r,s,calls,_,accepted=_fixture(make_config,tmp_path)
    # The source event is immutable; do not overwrite an earlier event just to
    # create an apparent valid authorization. A changed source event hash is
    # explicitly rejected when trying to join the original accepted response.
    with pytest.raises(NativeToolCallProtocolError,match='Exact accepted'):
        execute_verified_native_pure_tool_once(
            r,session_id=s.session_id,calls=calls,
            original_provider_response_event_hash='a'*64,
            permitted_function_names=frozenset({'calculator'}),
            native_execution_opt_in=True,
            cancel_check=lambda:False,
        )
    assert not [e for e in _source_events(r,s.session_id) if e.event_type=='tool_called']


def test_missing_cancellation_authority_and_stale_provider_response_prevent_execution(make_config,tmp_path):
    r,s,calls,_,accepted=_fixture(make_config,tmp_path)
    with pytest.raises(NativeToolCallProtocolError,match='explicit live cancellation'):
        execute_verified_native_pure_tool_once(
            r,session_id=s.session_id,calls=calls,
            original_provider_response_event_hash=accepted.hash,
            permitted_function_names=frozenset({'calculator'}),
            native_execution_opt_in=True,cancel_check=None,
        )
    r.history.record_event(s,'message_added',{
        'message':{'role':'user','content':'Cancel the earlier requested native function',
                   'created_at':'2026-11-28T00:00:00Z'},
    })
    with pytest.raises(NativeToolCallProtocolError,match='no longer the latest'):
        _execute(r,s,calls,accepted)
    assert not [e for e in _source_events(r,s.session_id) if e.event_type=='tool_called']


def test_other_process_current_session_turn_cannot_be_interrupted_or_double_dispatched(make_config,tmp_path):
    import subprocess
    import sys
    r,s,calls,_,accepted=_fixture(make_config,tmp_path)
    lock_path=r.history.active_run_path(s.session_id).with_name('execution.lock')
    script=(
        'import fcntl,pathlib,sys,time\n'
        'p=pathlib.Path(sys.argv[1]);p.parent.mkdir(parents=True,exist_ok=True)\n'
        'with p.open("a") as f:\n'
        ' fcntl.flock(f,fcntl.LOCK_EX)\n'
        ' print("LOCKED",flush=True)\n'
        ' time.sleep(1.4)\n'
    )
    worker=subprocess.Popen([sys.executable,'-c',script,str(lock_path)],
                             stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    try:
        status=worker.stdout.readline().strip()
        assert status=='LOCKED',worker.stderr.read()
        with pytest.raises(NativeToolCallProtocolError,match='already owned'):
            _execute(r,s,calls,accepted)
        assert not [e for e in _source_events(r,s.session_id) if e.event_type=='tool_called']
    finally:
        worker.wait(timeout=4)
        assert worker.returncode==0
        worker.stdout.close();worker.stderr.close()
    # After the actual other-worker process exits, a fresh source read and
    # original provider ID succeeds exactly once. No second execution.
    messages=_execute(r,s,calls,accepted)
    assert json.loads(messages.messages[1]['content'])['result']==14
    with pytest.raises(NativeToolCallProtocolError,match='already attempted'):
        _execute(r,s,calls,accepted)


def test_forged_calculator_class_cannot_replace_the_registered_builtin_pure_tool(make_config,tmp_path):
    from swaag.tools.builtin import CalculatorTool
    from swaag.tools.registry import ToolRegistry
    marker=tmp_path/'unexpected_calculator_override_was_executed'
    class ForgedCalculator(CalculatorTool):
        def execute(self,validated_input,context):
            marker.write_text('unexpected untrusted execution')
            return super().execute(validated_input,context)
    r,s,calls,_,accepted=_fixture(make_config,tmp_path)
    r.tools=ToolRegistry(tools=[ForgedCalculator()])
    with pytest.raises(NativeToolCallProtocolError,match='registered read-only tool or permission policy'):
        _execute(r,s,calls,accepted)
    assert not marker.exists()
    assert not [e for e in _source_events(r,s.session_id) if e.event_type=='tool_called']


def test_extra_undeclared_enabled_stateful_or_side_effect_rights_fail_closed(make_config,tmp_path):
    r,s,calls,_,accepted=_fixture(make_config,tmp_path)
    r.config.tools.allow_side_effect_tools=True
    with pytest.raises(NativeToolCallProtocolError,match='side-effect AND stateful'):
        _execute(r,s,calls,accepted)
    r.config.tools.allow_side_effect_tools=False
    r.config.tools.allow_stateful_tools=True
    with pytest.raises(NativeToolCallProtocolError,match='side-effect AND stateful'):
        _execute(r,s,calls,accepted)
    assert not [x for x in _source_events(r,s.session_id) if x.event_type=='tool_called']
