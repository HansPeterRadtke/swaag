"""Broker-gated native Qwen adapter: no request absent real-source authority."""
from __future__ import annotations

import json
import subprocess
import time
from types import SimpleNamespace

import pytest

from swaag.model import LlamaCppClient, ModelClientError, ModelNativeToolResponseUnsupported
from swaag.runtime import AgentRuntime
from swaag.native_loopback_agent import (
    NativeBrokerAdmission, _native_model_root,
    execute_native_readonly_loopback_once,
)
from swaag.native_broker_agent import (
    verify_shared_broker_admission, execute_native_brokered_readonly_round_trip_once,
    _BROKER_COMMAND,
)
from swaag.native_tool_protocol import NativeToolCallProtocolError
from tests.test_native_loopback_agent import local_native_provider


def runtime(make_config,tmp_path):
    cfg=make_config(
        model__base_url='http://10.8.0.7:14833/v1',
        model__profile_name='qwen3-coder-30b-a3b-instruct-q4-k-m',
        model__provider_name='llama.cpp',
        model__cache_enabled=False,
        model__completion_endpoint='/chat/completions',model__max_retries=0,
        tools__enabled=['calculator'],tools__allow_stateful_tools=False,
        tools__allow_side_effect_tools=False,
    )
    cfg.sessions.root=tmp_path/'sessions'
    rt=AgentRuntime(cfg)
    return rt


def status(*,state='active',owner='owner-20261128-swaag-core',expires=None):
    return json.dumps({'machines':{'thor':{'requests':[
        {'request_id':'rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa','owner':owner,'state':state,
         'expires_at':expires if expires is not None else time.time()+1200}
    ]}}})


def test_exact_broker_lease_checks_control_plane_and_one_idle_slot_without_generation(make_config,tmp_path,monkeypatch):
    rt=runtime(make_config,tmp_path); calls=[]
    def read(command,**kwargs):
        calls.append((command,kwargs));return SimpleNamespace(returncode=0,stdout=status(),stderr='')
    monkeypatch.setattr('swaag.native_broker_agent.subprocess.run',read)
    monkeypatch.setattr('swaag.native_broker_agent._read_direct_json',lambda url:[{'id':0,'is_processing':False}])
    permit=verify_shared_broker_admission(rt,lease_id='rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',cancel_check=lambda:False)
    assert type(permit) is NativeBrokerAdmission and permit.lease_id=='rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'
    assert _native_model_root(rt,permit)=='http://10.8.0.7:14833'
    assert len(calls)==1 and calls[0][0]==_BROKER_COMMAND
    assert calls[0][1]['timeout']==25 and calls[0][1]['stdin']==subprocess.DEVNULL
    assert not rt.history.list_session_entries()


@pytest.mark.parametrize('state,owner,expires',[('queued','owner-20261128-swaag-core',None),
    ('active','different_project',None),('active','owner-20261128-swaag-core',10)])
def test_reject_non_owner_denied_or_expired_source_without_slot_query(make_config,tmp_path,monkeypatch,state,owner,expires):
    rt=runtime(make_config,tmp_path)
    monkeypatch.setattr('swaag.native_broker_agent.subprocess.run',lambda *args,**kwargs:
                        SimpleNamespace(returncode=0,stdout=status(state=state,owner=owner,expires=expires),stderr=''))
    monkeypatch.setattr('swaag.native_broker_agent._read_direct_json',lambda *args,**kwargs:
                        pytest.fail('Denied lease must not contact model backend'))
    with pytest.raises(NativeToolCallProtocolError):
        verify_shared_broker_admission(rt,lease_id='rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',cancel_check=lambda:False)


def test_missing_or_busy_slots_fail_closed_without_model_or_tool_event(make_config,tmp_path,monkeypatch):
    rt=runtime(make_config,tmp_path)
    monkeypatch.setattr('swaag.native_broker_agent.subprocess.run',lambda *args,**kwargs:
                        SimpleNamespace(returncode=0,stdout=status(),stderr=''))
    for slots in ([{'id':0,'is_processing':True}],[], [{'id':0,'is_processing':'false'}]):
        monkeypatch.setattr('swaag.native_broker_agent._read_direct_json',lambda *args,**kwargs:slots)
        with pytest.raises(NativeToolCallProtocolError,match='slot'):
            execute_native_brokered_readonly_round_trip_once(
                rt,session_id='native_private_unstarted_test',user_request='Compute 17 plus 25.',
                function_name='calculator',lease_id='rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
                cancel_check=lambda:False,native_broker_execution_opt_in=True)
    assert not rt.history.list_session_entries()


def test_ordinary_loopback_entrypoint_still_rejects_private_broker_model(make_config,tmp_path,monkeypatch):
    rt=runtime(make_config,tmp_path)
    with pytest.raises(NativeToolCallProtocolError,match='Shared models require broker-admitted adapter'):
        execute_native_readonly_loopback_once(
            rt,session_id='cannot_promote_loopback',user_request='Compute 17+25',
            function_name='calculator',cancel_check=lambda:False,native_execution_opt_in=True)
    assert not rt.history.list_session_entries()


def test_brokered_client_transport_accepts_only_numeric_private_direct_endpoint(make_config):
    cfg=make_config(model__base_url='https://public.example/v1',model__completion_endpoint='/chat/completions')
    client=LlamaCppClient(cfg)
    with pytest.raises(ModelClientError):
        client.send_completion({'model':'bad','messages':[{'role':'user','content':'x'}]},
                               private_broker_admitted_only=True,private_loopback_only=True)
    with pytest.raises(ModelClientError,match='strict native|strict native|Strict native'):
        client.send_completion({'model':'bad','messages':[{'role':'user','content':'x'}]},
                               require_sse_done=True)
    with pytest.raises(ModelClientError,match='numeric local/private'):
        client.send_completion({'model':'bad','messages':[{'role':'user','content':'x'}]},
                               private_broker_admitted_only=True)


def test_private_direct_transport_retains_real_local_http_provider_sse_and_does_not_follow_proxy(monkeypatch,make_config):
    monkeypatch.setenv('HTTP_PROXY','http://127.0.0.1:1')
    monkeypatch.setenv('HTTPS_PROXY','http://127.0.0.1:1')
    monkeypatch.setenv('ALL_PROXY','http://127.0.0.1:1')
    monkeypatch.setenv('NO_PROXY','')
    with local_native_provider() as (base,server):
        cfg=make_config(model__base_url=base+'/v1',model__completion_endpoint='/chat/completions',
                        model__profile_name=server.model_alias)
        client=LlamaCppClient(cfg)
        from swaag.tools.builtin import CalculatorTool
        tool=CalculatorTool()
        offer={'model':server.model_alias,'messages':[{'role':'system','content':'Use calculator'},
                         {'role':'user','content':'Compute 17+25'}],
               'tools':[{'type':'function','function':{'name':tool.name,
                         'description':tool.description,'parameters':tool.input_schema}}],
               'tool_choice':'required','max_tokens':128,'cache_prompt':False}
        with pytest.raises(ModelNativeToolResponseUnsupported) as exc:
            client.send_completion(offer,private_broker_admitted_only=True,require_sse_done=True)
        assert server.http_completions==1
        assert exc.value.calls[0].provider_call_id=='call_actual_local_http_native_provider_987'
        assert exc.value.native_stream_done_received is True
        assert exc.value.network_request_sent is True


def test_separate_brokered_native_two_request_path_original_http_and_replay_no_side_effect(
    make_config,tmp_path,monkeypatch,
):
    """Genuine local HTTP/SSE generation simulation; real broker is tested separately."""
    from tests.test_native_loopback_agent import _runtime, _all_history
    with local_native_provider() as (base,server):
        rt=_runtime(make_config,tmp_path,base)
        permit=NativeBrokerAdmission(
            owner='owner-20261128-swaag-core',lease_id='rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
            model_alias=server.model_alias,base_url=base,verified_at='synthetic_test_only',
        )
        monkeypatch.setattr('swaag.native_broker_agent.verify_shared_broker_admission',
                            lambda *args,**kwargs:permit)
        # This private-only unit fixture substitutes ONLY the pinned target to
        # route the already independently-tested broker path through a fresh
        # local simulator. Production endpoint/pinning logic remains unpatched.
        monkeypatch.setattr('swaag.native_loopback_agent._native_model_root',
                            lambda runtime,permit:base)
        session=rt.create_or_load_session()
        result=execute_native_brokered_readonly_round_trip_once(
            rt,session_id=session.session_id,user_request='Use the registered calculator once for 17+25.',
            function_name='calculator',lease_id='rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
            cancel_check=lambda:False,native_broker_execution_opt_in=True,
            max_native_tool_tokens=128,max_final_answer_tokens=128,
        )
        assert server.http_completions==2
        assert result.final_assistant_text=='The registered calculator returned 42.'
        events=_all_history(rt,session.session_id)
        calls=[e for e in events if e.event_type=='tool_called']
        results=[e for e in events if e.event_type=='tool_result']
        requests=[e for e in events if e.event_type=='model_request_sent']
        assert len(calls)==len(results)==1 and len(requests)==2
        assert requests[-1].payload['request']['messages'][-1]['role']=='tool'
        assert requests[-1].payload['request']['messages'][-2]['role']=='assistant'
        messages=[e.payload['message'] for e in events if e.event_type=='message_added']
        assert [m['role'] for m in messages]==['user','assistant']
        assert messages[0]['metadata']['source']=='native_broker_original_user'
        assert messages[1]['metadata']['source']=='native_broker_verified_final_answer'
        assert not [e for e in events if e.event_type in ('model_retry_scheduled','model_call_failed')]
        assert events[-1].event_type=='turn_finished'
        assert events[-1].payload['execution_loop']=='native_broker_readonly'
        # A fresh process connecting to the exact original journal cannot
        # repeat an already-completed original model/tool transaction.
        fresh=AgentRuntime(rt.config)
        with pytest.raises(NativeToolCallProtocolError,match='never replay'):
            execute_native_brokered_readonly_round_trip_once(
                fresh,session_id=session.session_id,user_request='Use calculator once for 17+25.',
                function_name='calculator',lease_id='rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
                cancel_check=lambda:False,native_broker_execution_opt_in=True,
                max_native_tool_tokens=128,max_final_answer_tokens=128)
        assert server.http_completions==2
