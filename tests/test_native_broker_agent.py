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
    _BROKER_COMMAND, _EXCHANGE_COMMAND,
)
from swaag.native_tool_protocol import NativeToolCallProtocolError
from tests.test_native_loopback_agent import local_native_provider


@pytest.fixture(autouse=True)
def _private_source_is_a_synthetic_rfc1918_fixture(monkeypatch):
    monkeypatch.setenv('SWAAG_BROKERED_NATIVE_MODEL_URL','http://10.9.1.7:14833')


def runtime(make_config,tmp_path):
    cfg=make_config(
        model__base_url='http://10.9.1.7:14833/v1',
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


def exchange_status(*,lease_id='rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
                    state='active',included=True,criticality='temporary_project',
                    model='qwen3-coder-30b-a3b-instruct-q4-k-m:14833'):
    services=([{'host':'thor','name':model,'criticality':criticality,
               'purpose':'One original shared model call with exact owner lease '+lease_id,
               'resume_required':False}] if included else [])
    return json.dumps({'projects': {'owner-20261128-swaag-core': {
        'status':state,'services':services}}})


def read_broker_and_exchange(command,**kwargs):
    if command==_BROKER_COMMAND:
        return SimpleNamespace(returncode=0,stdout=status(),stderr='')
    if command==_EXCHANGE_COMMAND:
        return SimpleNamespace(returncode=0,stdout=exchange_status(),stderr='')
    raise AssertionError('Unexpected control plane command')


def test_exact_broker_lease_checks_control_plane_and_one_idle_slot_without_generation(make_config,tmp_path,monkeypatch):
    rt=runtime(make_config,tmp_path); calls=[]
    def read(command,**kwargs):
        calls.append((command,kwargs));return read_broker_and_exchange(command,**kwargs)
    monkeypatch.setattr('swaag.native_broker_agent.subprocess.run',read)
    monkeypatch.setattr('swaag.native_broker_agent._read_direct_json',lambda url:[{'id':0,'is_processing':False}])
    permit=verify_shared_broker_admission(rt,lease_id='rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',cancel_check=lambda:False)
    assert type(permit) is NativeBrokerAdmission and permit.lease_id=='rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'
    assert _native_model_root(rt,permit)=='http://10.9.1.7:14833'
    assert len(calls)==2 and [x[0] for x in calls]==[_BROKER_COMMAND,_EXCHANGE_COMMAND]
    assert all(x[1]['timeout']==25 and x[1]['stdin']==subprocess.DEVNULL for x in calls)
    assert not rt.history.list_session_entries()


@pytest.mark.parametrize('state,owner,expires',[('queued','owner-20261128-swaag-core',None),
    ('active','different_project',None),('active','owner-20261128-swaag-core',10)])
def test_reject_non_owner_denied_or_expired_source_without_slot_query(make_config,tmp_path,monkeypatch,state,owner,expires):
    rt=runtime(make_config,tmp_path)
    def deny_before_exchange(command,**kwargs):
        assert command==_BROKER_COMMAND, 'Expired, wrong-owner or queued lease must skip exchange'
        return SimpleNamespace(returncode=0,stdout=status(state=state,owner=owner,expires=expires),stderr='')
    monkeypatch.setattr('swaag.native_broker_agent.subprocess.run',deny_before_exchange)
    monkeypatch.setattr('swaag.native_broker_agent._read_direct_json',lambda *args,**kwargs:
                        pytest.fail('Denied lease must not contact model backend'))
    with pytest.raises(NativeToolCallProtocolError):
        verify_shared_broker_admission(rt,lease_id='rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',cancel_check=lambda:False)


def test_missing_or_busy_slots_fail_closed_without_model_or_tool_event(make_config,tmp_path,monkeypatch):
    rt=runtime(make_config,tmp_path)
    monkeypatch.setattr('swaag.native_broker_agent.subprocess.run',read_broker_and_exchange)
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


def test_private_broker_resumes_original_tool_only_after_pre_final_unsent_error_without_reexecution(
    make_config,tmp_path,monkeypatch,
):
    """Distinct model-free recovery: first provider effect+tool NEVER repeated."""
    from tests.test_native_loopback_agent import _runtime,_all_history
    from swaag.native_broker_agent import resume_verified_native_broker_final_answer_once
    with local_native_provider() as (base,server):
        server.mode='final_overflow'
        rt=_runtime(make_config,tmp_path,base)
        permit=NativeBrokerAdmission(owner='owner-20261128-swaag-core',
            lease_id='rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',model_alias=server.model_alias,
            base_url=base,verified_at='synthetic_local_http_only')
        monkeypatch.setattr('swaag.native_broker_agent.verify_shared_broker_admission',
                            lambda *args,**kwargs:permit)
        monkeypatch.setattr('swaag.native_loopback_agent._native_model_root',lambda *args,**kwargs:base)
        sess=rt.create_or_load_session()
        with pytest.raises(NativeToolCallProtocolError,match='context cannot fit'):
            execute_native_brokered_readonly_round_trip_once(
                rt,session_id=sess.session_id,user_request='Use calculator once for 17+25.',
                function_name='calculator',lease_id=permit.lease_id,
                cancel_check=lambda:False,native_broker_execution_opt_in=True,
                max_native_tool_tokens=128,max_final_answer_tokens=128)
        assert server.http_completions==1
        before=_all_history(rt,sess.session_id)
        assert len([e for e in before if e.event_type=='tool_called'])==1
        assert len([e for e in before if e.event_type=='tool_result'])==1
        assert len([e for e in before if e.event_type=='model_request_sent'])==1
        server.mode='calculator'
        fresh=AgentRuntime(rt.config)
        answer=resume_verified_native_broker_final_answer_once(
            fresh,session_id=sess.session_id,lease_id=permit.lease_id,
            cancel_check=lambda:False,native_broker_resume_opt_in=True,
            max_final_answer_tokens=128)
        assert answer.final_assistant_text=='The registered calculator returned 42.'
        after=_all_history(fresh,sess.session_id)
        assert [(e.sequence,e.hash) for e in before]==[(e.sequence,e.hash) for e in after[:len(before)]]
        assert sum(e.event_type=='model_request_sent' for e in after)==2
        assert sum(e.event_type=='tool_called' for e in after)==1
        assert sum(e.event_type=='tool_result' for e in after)==1
        assert server.http_completions==2
        with pytest.raises(NativeToolCallProtocolError,match='no prior final POST|original accepted model tool call'):
            resume_verified_native_broker_final_answer_once(
                AgentRuntime(rt.config),session_id=sess.session_id,lease_id=permit.lease_id,
                cancel_check=lambda:False,native_broker_resume_opt_in=True)
        assert server.http_completions==2


def test_brokered_unsafe_final_sent_once_never_resume_no_fake_recovery(
    make_config,tmp_path,monkeypatch,
):
    from tests.test_native_loopback_agent import _runtime, _all_history
    from swaag.native_broker_agent import resume_verified_native_broker_final_answer_once
    from swaag.model import ModelStreamProtocolError
    with local_native_provider() as (base,server):
        server.mode='final_no_done'
        rt=_runtime(make_config,tmp_path,base)
        permit=NativeBrokerAdmission(owner='owner-20261128-swaag-core',
            lease_id='rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',model_alias=server.model_alias,
            base_url=base,verified_at='synthetic_local_http_only')
        monkeypatch.setattr('swaag.native_broker_agent.verify_shared_broker_admission',
                            lambda *args,**kwargs:permit)
        monkeypatch.setattr('swaag.native_loopback_agent._native_model_root',lambda *args,**kwargs:base)
        sess=rt.create_or_load_session()
        with pytest.raises(ModelStreamProtocolError):
            execute_native_brokered_readonly_round_trip_once(
                rt,session_id=sess.session_id,user_request='Use calculator once for 17+25.',
                function_name='calculator',lease_id=permit.lease_id,
                cancel_check=lambda:False,native_broker_execution_opt_in=True,
                max_native_tool_tokens=128,max_final_answer_tokens=128)
        assert server.http_completions==2
        history=_all_history(rt,sess.session_id)
        assert sum(e.event_type=='model_request_sent' for e in history)==2
        assert sum(e.event_type=='tool_called' for e in history)==1
        assert sum(e.event_type=='model_call_failed' for e in history)==1
        with pytest.raises(NativeToolCallProtocolError,match='no prior final POST|original accepted model tool call'):
            resume_verified_native_broker_final_answer_once(
                AgentRuntime(rt.config),session_id=sess.session_id,lease_id=permit.lease_id,
                cancel_check=lambda:False,native_broker_resume_opt_in=True)
        assert server.http_completions==2


def test_broker_native_final_answer_projection_after_committed_response_never_replays_model_or_tool(
    make_config,tmp_path,monkeypatch,
):
    """Simulate the exact crash after accepted final model_response_received."""
    from tests.test_native_loopback_agent import _runtime,_all_history
    from swaag.native_broker_agent import repair_verified_native_broker_final_message_projection_once
    with local_native_provider() as (base,server):
        rt=_runtime(make_config,tmp_path,base)
        permit=NativeBrokerAdmission(owner='owner-20261128-swaag-core',
            lease_id='rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',model_alias=server.model_alias,
            base_url=base,verified_at='synthetic_local_http_only')
        monkeypatch.setattr('swaag.native_broker_agent.verify_shared_broker_admission',
                            lambda *args,**kwargs:permit)
        monkeypatch.setattr('swaag.native_loopback_agent._native_model_root',lambda *args,**kwargs:base)
        sess=rt.create_or_load_session()
        original_record=rt.history.record_event
        def crash_after_final(state,kind,payload,*args,**kwargs):
            if kind=='message_added' and payload['message']['role']=='assistant':
                raise OSError('synthetic crash after broker-native original final provider response')
            return original_record(state,kind,payload,*args,**kwargs)
        rt.history.record_event=crash_after_final
        with pytest.raises(OSError,match='synthetic crash'):
            execute_native_brokered_readonly_round_trip_once(
                rt,session_id=sess.session_id,user_request='Use calculator once for 17+25.',
                function_name='calculator',lease_id=permit.lease_id,
                cancel_check=lambda:False,native_broker_execution_opt_in=True,
                max_native_tool_tokens=128,max_final_answer_tokens=128)
        assert server.http_completions==2
        original=_all_history(rt,sess.session_id)
        assert original[-1].event_type=='model_response_received'
        assert original[-1].payload['native_final_stream_done'] is True
        # The broker projection's real host/model pin is independently tested
        # in source/lease tests above; here only the local recovery is exercised.
        fresh=AgentRuntime(rt.config)
        with pytest.raises(NativeToolCallProtocolError,match='Explicit local broker-native'):
            repair_verified_native_broker_final_message_projection_once(
                fresh,session_id=sess.session_id,cancel_check=lambda:False)
        recovered=repair_verified_native_broker_final_message_projection_once(
            fresh,session_id=sess.session_id,cancel_check=lambda:False,
            native_broker_projection_opt_in=True)
        assert recovered.content=='The registered calculator returned 42.'
        assert recovered.metadata['source']=='native_broker_verified_final_answer'
        assert recovered.metadata['projection_recovered_after_original_final_commit'] is True
        final_events=_all_history(fresh,sess.session_id)
        assert [e.hash for e in final_events[:len(original)]]==[e.hash for e in original]
        assert [e.event_type for e in final_events[-2:]]==['message_added','turn_finished']
        assert final_events[-1].payload['execution_loop']=='native_broker_readonly'
        assert sum(e.event_type=='tool_called' for e in final_events)==1
        assert server.http_completions==2
        with pytest.raises(NativeToolCallProtocolError,match='Latest original source is not'):
            repair_verified_native_broker_final_message_projection_once(
                AgentRuntime(rt.config),session_id=sess.session_id,cancel_check=lambda:False,
                native_broker_projection_opt_in=True)
        assert server.http_completions==2


def test_brokered_native_private_endpoint_is_required_from_process_local_configuration(
    make_config,tmp_path,monkeypatch,
):
    rt=runtime(make_config,tmp_path)
    def forbidden(*args,**kwargs):
        pytest.fail('Missing private endpoint must fail before Raspi or model network')
    monkeypatch.delenv('SWAAG_BROKERED_NATIVE_MODEL_URL',raising=False)
    monkeypatch.setattr('swaag.native_broker_agent.subprocess.run',forbidden)
    with pytest.raises(NativeToolCallProtocolError,match='private native model URL'):
        verify_shared_broker_admission(
            rt,lease_id='rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',cancel_check=lambda:False)
    assert not rt.history.list_session_entries()


@pytest.mark.parametrize('endpoint',[
    'http://public.example:14833','https://10.9.1.7:14833',
    'http://127.0.0.1:14833','http://10.9.1.7:14833/other',
    'http://user:token@10.9.1.7:14833',
    'http://10.9.1.7:14833/?key=fake',
    'http://10.9.1.7:999999',
    'http://[fd00::7]:14833',
])
def test_brokered_native_never_falls_back_to_public_dns_https_loopback_or_credentials(
    make_config,tmp_path,monkeypatch,endpoint,
):
    rt=runtime(make_config,tmp_path)
    monkeypatch.setenv('SWAAG_BROKERED_NATIVE_MODEL_URL',endpoint)
    def forbidden(*args,**kwargs):
        pytest.fail('Unapproved private endpoint must fail without network')
    monkeypatch.setattr('swaag.native_broker_agent.subprocess.run',forbidden)
    with pytest.raises(NativeToolCallProtocolError):
        verify_shared_broker_admission(
            rt,lease_id='rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',cancel_check=lambda:False)
    assert not rt.history.list_session_entries()


def test_strict_brokered_http_transport_refuses_provider_redirect_without_following_it(make_config):
    from swaag.model import ModelHTTPError, ModelStreamProtocolError
    with local_native_provider() as (base,server):
        server.mode='redirect'
        cfg=make_config(model__base_url=base+'/v1',model__completion_endpoint='/chat/completions',
                        model__profile_name=server.model_alias)
        client=LlamaCppClient(cfg)
        from swaag.tools.builtin import CalculatorTool
        tool=CalculatorTool()
        request={'model':server.model_alias,
                 'messages':[{'role':'system','content':'Use calculator'},
                             {'role':'user','content':'Compute 17+25'}],
                 'tools':[{'type':'function','function':{'name':tool.name,
                           'description':tool.description,'parameters':tool.input_schema}}],
                 'tool_choice':'required','max_tokens':128,'cache_prompt':False}
        with pytest.raises((ModelHTTPError,ModelStreamProtocolError)):
            client.send_completion(request,private_broker_admitted_only=True,require_sse_done=True)
        assert server.http_completions==1


@pytest.mark.parametrize('exchange_mode', [
    'missing_registration','stale_report','wrong_model','wrong_purpose',
    'wrong_criticality','exchange_denied','exchange_malformed',
])
def test_native_private_broker_verifies_exact_current_exchange_model_lease_before_any_send(
    make_config,tmp_path,monkeypatch,exchange_mode,
):
    rt=runtime(make_config,tmp_path);observed=[]
    def read(command,**kwargs):
        observed.append(command)
        if command==_BROKER_COMMAND:
            return SimpleNamespace(returncode=0,stdout=status(),stderr='')
        assert command==_EXCHANGE_COMMAND
        if exchange_mode=='exchange_denied':
            return SimpleNamespace(returncode=255,stdout='',stderr='unavailable')
        if exchange_mode=='exchange_malformed':
            return SimpleNamespace(returncode=0,stdout='not json',stderr='')
        if exchange_mode=='missing_registration':
            content=exchange_status(included=False)
        elif exchange_mode=='stale_report':
            content=exchange_status(state='idle')
        elif exchange_mode=='wrong_model':
            content=exchange_status(model='other-model:14833')
        elif exchange_mode=='wrong_purpose':
            content=exchange_status(lease_id='rb_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb')
        elif exchange_mode=='wrong_criticality':
            content=exchange_status(criticality='continuous')
        else:
            raise AssertionError('Unrecognized test mode')
        return SimpleNamespace(returncode=0,stdout=content,stderr='')
    monkeypatch.setattr('swaag.native_broker_agent.subprocess.run',read)
    monkeypatch.setattr('swaag.native_broker_agent._read_direct_json',lambda *a,**k:
                        pytest.fail('No model/backend probe after unregistered dependency'))
    with pytest.raises(NativeToolCallProtocolError):
        execute_native_brokered_readonly_round_trip_once(
            rt,session_id='broker_without_registered_project_model',
            user_request='Read no model until registered.',function_name='calculator',
            lease_id='rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
            cancel_check=lambda:False,native_broker_execution_opt_in=True)
    assert observed==[_BROKER_COMMAND,_EXCHANGE_COMMAND]
    assert not rt.history.list_session_entries()


def test_broker_native_model_stream_cancellation_or_unknown_authority_never_executes_tool_or_resumes(
    make_config,tmp_path,monkeypatch,
):
    """Cancellation *during* the first streamed provider request is not a completed tool.

    Only a different real scenario—cancellation AFTER a completed tool and
    BEFORE any final POST—may qualify for final-only resume. A partially
    streamed native function must never be inferred or re-executed.
    """
    from tests.test_native_loopback_agent import _runtime,_all_history
    from swaag.native_broker_agent import resume_verified_native_broker_final_answer_once
    from swaag.native_recovery_status import inspect_native_final_resume_source
    from swaag.preemption import ModelCallPreempted
    with local_native_provider() as (base,server):
        server.mode='slow_cancel_during_stream'
        rt=_runtime(make_config,tmp_path,base)
        permit=NativeBrokerAdmission(
            owner='owner-20261128-swaag-core',lease_id='rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
            model_alias=server.model_alias,base_url=base,verified_at='synthetic_http_only')
        monkeypatch.setattr('swaag.native_broker_agent.verify_shared_broker_admission',
                            lambda *args,**kwargs:permit)
        monkeypatch.setattr('swaag.native_loopback_agent._native_model_root',
                            lambda *args,**kwargs:base)
        session=rt.create_or_load_session()
        def cancel_during_actual_source_stream():
            return server.http_completions>=1
        with pytest.raises(ModelCallPreempted):
            execute_native_brokered_readonly_round_trip_once(
                rt,session_id=session.session_id,user_request='Calculate 17+25 with the advertised tool once.',
                function_name='calculator',lease_id=permit.lease_id,
                cancel_check=cancel_during_actual_source_stream,
                native_broker_execution_opt_in=True,
                max_native_tool_tokens=128,max_final_answer_tokens=128)
        assert server.http_completions==1
        history=_all_history(rt,session.session_id)
        assert sum(e.event_type=='model_request_sent' for e in history)==1
        assert sum(e.event_type=='model_call_failed' for e in history)==1
        assert not [e for e in history if e.event_type in (
            'tool_called','tool_result','model_response_received','model_retry_scheduled','turn_finished')]
        failure=next(e.payload for e in history if e.event_type=='model_call_failed')
        assert failure['automatic_retry_suppressed'] is True
        assert failure['provider_effect_uncertain'] is True
        readback=inspect_native_final_resume_source(AgentRuntime(rt.config),session.session_id)
        assert readback['source_eligible'] is False
        with pytest.raises(NativeToolCallProtocolError,match='original accepted model tool call|no prior final POST'):
            resume_verified_native_broker_final_answer_once(
                AgentRuntime(rt.config),session_id=session.session_id,lease_id=permit.lease_id,
                cancel_check=lambda:False,native_broker_resume_opt_in=True,
                max_final_answer_tokens=128)
        assert server.http_completions==1
