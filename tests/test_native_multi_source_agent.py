"""Original local HTTP/SSE for two real registered native AST tools in ONE session."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass,field
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import ast
import hashlib
import json
from pathlib import Path
import threading

import pytest

from swaag.native_loopback_agent import NativeBrokerAdmission
from swaag.native_multi_source_agent import execute_brokered_two_native_source_inspections_once
from swaag.native_tool_protocol import NativeToolCallProtocolError
from swaag.native_tool_messages import serialize_verified_native_tool_turn
from swaag.native_tool_protocol import NativeToolCallAccumulator
from tests.test_native_loopback_agent import _runtime,_all_history


@dataclass
class ModelState:
    model_alias: str='test_loopback_model_origin_source'
    first_path: str=''
    second_path: str=''
    mode: str='good'
    sent: list[dict]=field(default_factory=list)
    n_tokens: int=100
    def model_call(self,request):
        self.sent.append(request)
        return len(self.sent)


@contextmanager
def local_two_native_tool_provider():
    state=ModelState()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def json(self,obj,status=200):
            raw=json.dumps(obj,ensure_ascii=True).encode()
            self.send_response(status);self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(raw)))
            self.send_header('Connection','close');self.end_headers();self.wfile.write(raw)
            self.wfile.flush();self.close_connection=True
        def do_GET(self):
            if self.path=='/props':
                self.json({'model_alias':state.model_alias,'chat_template':'fixed_native_two_source_template',
                           'default_generation_settings':{'n_ctx':16384}})
            elif self.path=='/slots':self.json([{'id':0,'is_processing':False}])
            else:self.json({},status=404)
        def do_POST(self):
            raw=self.rfile.read(int(self.headers.get('Content-Length','0')))
            data=json.loads(raw)
            if self.path=='/apply-template':
                roles=[m['role'] for m in data.get('messages',[])]
                if 'tools' in data:
                    assert roles in (['system','user'],['system','user','assistant','tool'])
                    assert data['tool_choice']=='required' and len(data['tools'])==1
                else:
                    assert roles==['system','user','assistant','tool','assistant','tool']
                    assert 'tool_choice' not in data
                self.json({'prompt':json.dumps(data,sort_keys=True)})
                return
            if self.path=='/tokenize':
                self.json({'tokens':list(range(state.n_tokens))});return
            if self.path!='/v1/chat/completions':
                self.json({},status=404);return
            assert data['stream'] is True and data['model']==state.model_alias
            count=state.model_call(data)
            roles=[m['role'] for m in data['messages']]
            if count in (1,2):
                assert 'tools' in data and data['tool_choice']=='required'
                assert data['tools'][0]['function']['name']=='python_source_structure'
                assert roles==(['system','user'] if count==1 else ['system','user','assistant','tool'])
                if count==2:
                    assert data['messages'][2]['tool_calls'][0]['id']=='call_source_first_original_111'
                    assert data['messages'][3]['tool_call_id']=='call_source_first_original_111'
                    assert json.loads(data['messages'][3]['content'])['counts']['top_level_test_functions']>=1
                path=state.first_path if count==1 else state.second_path
                if count==2 and state.mode=='wrong_second_path':path=state.first_path
                call_id='call_source_first_original_111' if count==1 or state.mode=='reused_second_id' else 'call_source_second_original_222'
                args=json.dumps({'path':path},separators=(',',':'))
                half=len(args)//2
                parts=[
                    {'choices':[{'index':0,'delta':{'tool_calls':[
                        {'index':0,'id':call_id,'type':'function','function':{
                            'name':'python_source_structure','arguments':args[:half]}}]},'finish_reason':None}]},
                    {'choices':[{'index':0,'delta':{'tool_calls':[
                        {'index':0,'function':{'arguments':args[half:]}}]},'finish_reason':None}]},
                    {'choices':[{'index':0,'delta':{},'finish_reason':'tool_calls'}]},
                    {'choices':[],'usage':{'prompt_tokens':state.n_tokens,'completion_tokens':24}},
                ]
            else:
                assert count==3 and 'tools' not in data and 'tool_choice' not in data
                assert roles==['system','user','assistant','tool','assistant','tool']
                assert data['messages'][2]['tool_calls'][0]['id']=='call_source_first_original_111'
                assert data['messages'][3]['tool_call_id']=='call_source_first_original_111'
                assert data['messages'][4]['tool_calls'][0]['id']=='call_source_second_original_222'
                assert data['messages'][5]['tool_call_id']=='call_source_second_original_222'
                first=json.loads(data['messages'][3]['content'])
                second=json.loads(data['messages'][5]['content'])
                a=first['counts']['top_level_test_functions'];b=second['counts']['top_level_test_functions']
                a_name=next(x['name'] for x in first['top_level_functions'] if x['name'].startswith('test_'))
                b_name=next(x['name'] for x in second['top_level_functions'] if x['name'].startswith('test_'))
                answer=json.dumps({'first':{'count':a,'first_test':a_name},
                                   'second':{'count':b,'first_test':b_name},
                                   'combined_count':a+b},separators=(',',':'))
                if state.mode=='unsupported_final_content':
                    answer='Both source files inspected successfully.'
                elif state.mode=='swapped_source_facts':
                    answer=json.dumps({'first':{'count':b,'first_test':b_name},
                                       'second':{'count':a,'first_test':a_name},
                                       'combined_count':a+b},separators=(',',':'))
                elif state.mode=='extra_final_field':
                    answer=json.dumps({'first':{'count':a,'first_test':a_name},
                                       'second':{'count':b,'first_test':b_name},
                                       'combined_count':a+b,'unverified':'model invented'},separators=(',',':'))
                elif state.mode=='duplicate_final_field':
                    answer=answer[:-1]+',"combined_count":'+str(a+b)+'}'
                elif state.mode=='nonfinite_final_field':
                    answer=answer.replace('"combined_count":'+str(a+b), '"combined_count":NaN')
                parts=[
                    {'choices':[{'index':0,'delta':{'content':answer[:len(answer)//2]},'finish_reason':None}]},
                    {'choices':[{'index':0,'delta':{'content':answer[len(answer)//2:]},'finish_reason':'stop'}]},
                    {'choices':[],'usage':{'prompt_tokens':state.n_tokens,'completion_tokens':36}},
                ]
            self.send_response(200)
            self.send_header('Content-Type','text/event-stream; charset=utf-8')
            self.send_header('Connection','close');self.end_headers()
            for line in parts:
                self.wfile.write(('data: '+json.dumps(line)+'\n\n').encode());self.wfile.flush()
            if not ((state.mode=='second_no_done' and count==2) or
                    (state.mode=='final_no_done' and count==3)):
                self.wfile.write(b'data: [DONE]\n\n')
            self.wfile.flush()
            self.close_connection=True
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:yield f'http://127.0.0.1:{server.server_port}',state
    finally:server.shutdown();server.server_close();thread.join(timeout=2)


def write_src(tmp_path):
    first=tmp_path/'first_source.py';second=tmp_path/'second_source.py'
    first.write_text('def test_alpha():\n  pass\n\ndef test_beta():\n  pass\n')
    second.write_text('def test_gamma():\n  pass\n\ndef test_delta():\n  pass\n\ndef helper():\n  pass\n')
    return str(first),str(second)


def run_local(make_config,tmp_path,monkeypatch,mode='good',cancel_after_first=False):
    first,second=write_src(tmp_path)
    with local_two_native_tool_provider() as (base,server):
        server.first_path=first;server.second_path=second;server.mode=mode
        rt=_runtime(make_config,tmp_path,base,tool='python_source_structure',stateful=True,roots=[tmp_path])
        permit=NativeBrokerAdmission(owner='owner-20261128-swaag-core',
             lease_id='rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
             model_alias=server.model_alias,base_url=base,verified_at='fake_original_source_only')
        monkeypatch.setattr('swaag.native_multi_source_agent.verify_shared_broker_admission',
                            lambda *args,**kwargs:permit)
        monkeypatch.setattr('swaag.native_loopback_agent._native_model_root',lambda *a,**k:base)
        monkeypatch.setattr('swaag.native_multi_source_agent._native_model_root',lambda *a,**k:base)
        sess=rt.create_or_load_session()
        text=f'Inspect first {first} then second {second} using registered AST readers. Give each test count and first test names and combined count.'
        def genuine_cancel_check():
            if not cancel_after_first:
                return False
            return any(e.event_type=='tool_result' for e in rt.history.read_history(sess.session_id))
        try:
            result=execute_brokered_two_native_source_inspections_once(
                rt,session_id=sess.session_id,user_request=text,
                first_source_path=first,second_source_path=second,
                lease_id=permit.lease_id,cancel_check=genuine_cancel_check,
                explicit_two_step_opt_in=True,max_tool_tokens=128,max_final_tokens=128)
        except Exception as exc:
            result=exc
        yield result,server,rt,sess.session_id,first,second


def test_two_real_local_http_native_ast_tools_one_durable_session_with_three_role_bound_model_requests(make_config,tmp_path,monkeypatch):
    for result,server,rt,sid,first,second in run_local(make_config,tmp_path,monkeypatch):
        if isinstance(result,Exception):raise result
        assert server.sent and len(server.sent)==3
        assert result.model_requests_sent==3 and result.registered_tool_results==2
        assert result.first_provider_call_id!='' and result.second_provider_call_id!=''
        rows=_all_history(rt,sid)
        assert sum(x.event_type=='model_request_sent' for x in rows)==3
        assert sum(x.event_type=='tool_called' for x in rows)==2
        assert sum(x.event_type=='tool_result' for x in rows)==2
        assert sum(x.event_type=='turn_started' for x in rows)==1
        assert sum(x.event_type=='turn_finished' for x in rows)==1
        evaluation=[x for x in rows if x.event_type=='completion_evaluated']
        assert len(evaluation)==1 and evaluation[0].payload['complete'] is True
        assert evaluation[0].payload['source_combined_test_count']==4
        assert [m['role'] for m in server.sent[-1]['messages']]==[
            'system','user','assistant','tool','assistant','tool']
        assert json.loads(result.final_assistant_text)['combined_count']==4
        assert 'test_alpha' in result.final_assistant_text
        assert 'test_gamma' in result.final_assistant_text
        assert all(x.payload['budget_report']['exact_native_input_tokens']==100
                   for x in rows if x.event_type=='model_request_sent')
        with pytest.raises(NativeToolCallProtocolError,match='never replay|original message|source'):
            execute_brokered_two_native_source_inspections_once(
                rt,session_id=sid,user_request=server.sent[0]['messages'][1]['content'],
                first_source_path=first,second_source_path=second,
                lease_id='rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
                cancel_check=lambda:False,explicit_two_step_opt_in=True,
                max_tool_tokens=128,max_final_tokens=128)
        assert len(server.sent)==3


def test_wrong_second_path_no_tool_execution_or_automatic_model_retry(make_config,tmp_path,monkeypatch):
    for result,server,rt,sid,first,second in run_local(make_config,tmp_path,monkeypatch,'wrong_second_path'):
        assert isinstance(result,NativeToolCallProtocolError)
        rows=_all_history(rt,sid)
        assert len(server.sent)==2
        assert sum(x.event_type=='tool_called' for x in rows)==1
        assert sum(x.event_type=='tool_result' for x in rows)==1
        assert sum(x.event_type=='model_call_failed' for x in rows)==1
        assert sum(x.event_type=='model_retry_scheduled' for x in rows)==0
        assert sum(x.event_type=='turn_finished' for x in rows)==0


def test_duplicate_provider_id_second_native_tool_refused_before_tool(make_config,tmp_path,monkeypatch):
    for result,server,rt,sid,first,second in run_local(make_config,tmp_path,monkeypatch,'reused_second_id'):
        assert isinstance(result,NativeToolCallProtocolError)
        rows=_all_history(rt,sid)
        assert len(server.sent)==2
        assert sum(x.event_type=='tool_called' for x in rows)==1
        assert sum(x.event_type=='tool_result' for x in rows)==1
        assert sum(x.event_type=='model_call_failed' for x in rows)==1
        assert sum(x.event_type=='turn_finished' for x in rows)==0


def test_native_multistep_explicit_cancel_after_real_first_tool_never_sends_second_model(make_config,tmp_path,monkeypatch):
    for result,server,rt,sid,first,second in run_local(
        make_config,tmp_path,monkeypatch,cancel_after_first=True,
    ):
        assert isinstance(result,NativeToolCallProtocolError)
        original=_all_history(rt,sid)
        assert len(server.sent)==1
        assert sum(e.event_type=='model_request_sent' for e in original)==1
        assert sum(e.event_type=='tool_result' for e in original)==1
        assert not any(e.event_type in ('model_call_failed','tool_error','turn_finished') for e in original)
        assert original[-1].event_type=='tool_result'
        assert 'cancel' in str(result).lower()


def test_default_native_tool_serializer_still_rejects_previous_completed_call_without_new_opt_in(
    make_config,tmp_path,monkeypatch,
):
    for result,server,rt,sid,first,second in run_local(make_config,tmp_path,monkeypatch):
        if isinstance(result,Exception):raise result
        events=_all_history(rt,sid)
        second_response=[e for e in events if e.event_type=='model_response_received'][1]
        parser=NativeToolCallAccumulator(max_calls=1,max_chunks=4096)
        for f in second_response.payload['provider_native_tool_fragments']:
            parser.add({'choices':[{'index':0,'delta':{'tool_calls':[f]}}]})
        calls=parser.finish()
        with pytest.raises(NativeToolCallProtocolError,match='Unverified previous native tool|Unknown native'):
            serialize_verified_native_tool_turn(
                calls,events,original_provider_response_event_hash=second_response.hash,
                permitted_function_names=frozenset({'python_source_structure'}),
            )
        verified=serialize_verified_native_tool_turn(
            calls,events,original_provider_response_event_hash=second_response.hash,
            permitted_function_names=frozenset({'python_source_structure'}),
            max_prior_completed_native_calls=1,
        )
        assert len(verified.messages)==2
        assert verified.source_references[0]['source_tool_result_hash']==next(
            e.hash for e in events if e.event_type=='tool_result' and
            e.payload.get('provider_response_event_hash')==second_response.hash)


def test_native_second_provider_stream_without_terminal_done_does_not_execute_second_tool_or_retry(
    make_config,tmp_path,monkeypatch,
):
    for result,server,rt,sid,first,second in run_local(
        make_config,tmp_path,monkeypatch,'second_no_done',
    ):
        assert isinstance(result,Exception)
        rows=_all_history(rt,sid)
        assert len(server.sent)==2
        assert sum(e.event_type=='model_request_sent' for e in rows)==2
        assert sum(e.event_type=='model_response_received' for e in rows)==1
        assert sum(e.event_type=='tool_called' for e in rows)==1
        assert sum(e.event_type=='tool_result' for e in rows)==1
        assert sum(e.event_type=='model_call_failed' for e in rows)==1
        assert sum(e.event_type=='model_retry_scheduled' for e in rows)==0
        assert sum(e.event_type=='turn_finished' for e in rows)==0


def test_native_final_provider_stream_without_done_keeps_both_real_tool_results_but_no_final_turn(
    make_config,tmp_path,monkeypatch,
):
    for result,server,rt,sid,first,second in run_local(
        make_config,tmp_path,monkeypatch,'final_no_done',
    ):
        assert isinstance(result,Exception)
        rows=_all_history(rt,sid)
        assert len(server.sent)==3
        assert sum(e.event_type=='model_request_sent' for e in rows)==3
        assert sum(e.event_type=='model_response_received' for e in rows)==2
        assert sum(e.event_type=='tool_called' for e in rows)==2
        assert sum(e.event_type=='tool_result' for e in rows)==2
        assert sum(e.event_type=='model_call_failed' for e in rows)==1
        assert sum(e.event_type=='turn_finished' for e in rows)==0
        assert sum(e.event_type=='model_retry_scheduled' for e in rows)==0


def test_two_native_tool_session_resumes_after_first_completed_tool_without_repeating_any_original_effect(
    make_config,tmp_path,monkeypatch,
):
    from swaag.runtime import AgentRuntime
    from swaag.native_multi_source_agent import resume_brokered_two_native_source_inspections_after_first_once
    for first_error,server,rt,sid,first_path,second_path in run_local(
        make_config,tmp_path,monkeypatch,cancel_after_first=True,
    ):
        assert isinstance(first_error,NativeToolCallProtocolError)
        original=_all_history(rt,sid)
        assert original[-1].event_type=='tool_result'
        assert len(server.sent)==1
        fresh=AgentRuntime(rt.config)
        result=resume_brokered_two_native_source_inspections_after_first_once(
            fresh,session_id=sid,first_source_path=first_path,
            second_source_path=second_path,lease_id='rb_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb',
            cancel_check=lambda:False,explicit_two_step_resume_opt_in=True,
            max_tool_tokens=128,max_final_tokens=128)
        assert result.registered_tool_results==2
        assert len(server.sent)==3
        completed=_all_history(fresh,sid)
        assert [e.hash for e in completed[:len(original)]]==[e.hash for e in original]
        assert sum(e.event_type=='model_request_sent' for e in completed)==3
        assert sum(e.event_type=='tool_called' for e in completed)==2
        assert sum(e.event_type=='tool_result' for e in completed)==2
        assert sum(e.event_type=='turn_finished' for e in completed)==1
        assert json.loads(result.final_assistant_text)['combined_count']==4
        with pytest.raises(NativeToolCallProtocolError):
            resume_brokered_two_native_source_inspections_after_first_once(
                AgentRuntime(rt.config),session_id=sid,
                first_source_path=first_path,second_source_path=second_path,
                lease_id='rb_cccccccccccccccccccccccccccccccc',
                cancel_check=lambda:False,explicit_two_step_resume_opt_in=True)
        assert len(server.sent)==3


def test_uncertain_second_native_model_post_never_resumed_or_replayed(
    make_config,tmp_path,monkeypatch,
):
    from swaag.runtime import AgentRuntime
    from swaag.native_multi_source_agent import resume_brokered_two_native_source_inspections_after_first_once
    for first_error,server,rt,sid,first_path,second_path in run_local(
        make_config,tmp_path,monkeypatch,cancel_after_first=True,
    ):
        assert isinstance(first_error,NativeToolCallProtocolError)
        server.mode='second_no_done'
        fresh=AgentRuntime(rt.config)
        with pytest.raises(Exception):
            resume_brokered_two_native_source_inspections_after_first_once(
                fresh,session_id=sid,first_source_path=first_path,
                second_source_path=second_path,
                lease_id='rb_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb',
                cancel_check=lambda:False,explicit_two_step_resume_opt_in=True,
                max_tool_tokens=128,max_final_tokens=128)
        assert len(server.sent)==2
        records=_all_history(fresh,sid)
        assert sum(e.event_type=='model_request_sent' for e in records)==2
        assert sum(e.event_type=='model_call_failed' for e in records)==1
        assert sum(e.event_type=='tool_called' for e in records)==1
        with pytest.raises(NativeToolCallProtocolError):
            resume_brokered_two_native_source_inspections_after_first_once(
                AgentRuntime(rt.config),session_id=sid,
                first_source_path=first_path,second_source_path=second_path,
                lease_id='rb_cccccccccccccccccccccccccccccccc',
                cancel_check=lambda:False,explicit_two_step_resume_opt_in=True)
        assert len(server.sent)==2


def test_second_completed_native_tool_allows_fresh_final_only_without_repeating_source_reads(
    make_config,tmp_path,monkeypatch,
):
    from swaag.runtime import AgentRuntime
    from swaag.native_multi_source_agent import resume_brokered_two_native_final_answer_only_once
    first,second=write_src(tmp_path)
    with local_two_native_tool_provider() as (base,server):
        server.first_path=first;server.second_path=second
        rt=_runtime(make_config,tmp_path,base,tool='python_source_structure',stateful=True,roots=[tmp_path])
        permit=NativeBrokerAdmission(owner='owner-20261128-swaag-core',
            lease_id='rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
            model_alias=server.model_alias,base_url=base,verified_at='fixture_only')
        monkeypatch.setattr('swaag.native_multi_source_agent.verify_shared_broker_admission',lambda *a,**k:permit)
        monkeypatch.setattr('swaag.native_loopback_agent._native_model_root',lambda *a,**k:base)
        monkeypatch.setattr('swaag.native_multi_source_agent._native_model_root',lambda *a,**k:base)
        state=rt.create_or_load_session()
        user=f'Read {first} and then {second}; summarize test counts and first test names.'
        def cancel_after_second():
            return sum(e.event_type=='tool_result' for e in rt.history.read_history(state.session_id))>=2
        with pytest.raises(NativeToolCallProtocolError,match='cancel'):
            execute_brokered_two_native_source_inspections_once(
                rt,session_id=state.session_id,user_request=user,
                first_source_path=first,second_source_path=second,
                lease_id=permit.lease_id,cancel_check=cancel_after_second,
                explicit_two_step_opt_in=True,max_tool_tokens=128,max_final_tokens=128)
        assert len(server.sent)==2
        original=_all_history(rt,state.session_id)
        assert original[-1].event_type=='tool_result'
        fresh=AgentRuntime(rt.config)
        answer=resume_brokered_two_native_final_answer_only_once(
            fresh,session_id=state.session_id,first_source_path=first,
            second_source_path=second,lease_id='rb_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb',
            cancel_check=lambda:False,explicit_two_source_final_resume_opt_in=True,
            max_final_tokens=128)
        assert len(server.sent)==3
        assert json.loads(answer.final_assistant_text)['combined_count']==4
        completed=_all_history(fresh,state.session_id)
        assert [e.hash for e in completed[:len(original)]]==[e.hash for e in original]
        assert sum(e.event_type=='tool_called' for e in completed)==2
        assert sum(e.event_type=='model_request_sent' for e in completed)==3
        with pytest.raises(NativeToolCallProtocolError):
            resume_brokered_two_native_final_answer_only_once(
                AgentRuntime(rt.config),session_id=state.session_id,
                first_source_path=first,second_source_path=second,
                lease_id='rb_cccccccccccccccccccccccccccccccc',
                cancel_check=lambda:False,explicit_two_source_final_resume_opt_in=True)
        assert len(server.sent)==3


def test_native_two_step_resume_after_first_refuses_revoked_source_tool_permission_before_provider_post(
    make_config,tmp_path,monkeypatch,
):
    from swaag.runtime import AgentRuntime
    from swaag.native_multi_source_agent import resume_brokered_two_native_source_inspections_after_first_once
    for first_error,server,rt,sid,first,second in run_local(
        make_config,tmp_path,monkeypatch,cancel_after_first=True,
    ):
        assert isinstance(first_error,NativeToolCallProtocolError)
        assert len(server.sent)==1
        new_config=rt.config
        new_config.tools.allow_side_effect_tools=True
        with pytest.raises(NativeToolCallProtocolError,match='revoked'):
            resume_brokered_two_native_source_inspections_after_first_once(
                AgentRuntime(new_config),session_id=sid,first_source_path=first,
                second_source_path=second,lease_id='rb_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb',
                cancel_check=lambda:False,explicit_two_step_resume_opt_in=True,
                max_tool_tokens=128,max_final_tokens=128)
        assert len(server.sent)==1


def test_native_two_step_resume_refuses_tampered_first_tool_result_even_when_lease_would_be_valid(
    make_config,tmp_path,monkeypatch,
):
    from copy import deepcopy
    from swaag.runtime import AgentRuntime
    from swaag.native_multi_source_agent import resume_brokered_two_native_source_inspections_after_first_once
    for first_error,server,rt,sid,first,second in run_local(
        make_config,tmp_path,monkeypatch,cancel_after_first=True,
    ):
        assert isinstance(first_error,NativeToolCallProtocolError)
        pristine=_all_history(rt,sid)
        mutated=deepcopy(pristine)
        mutated[-1].payload['output']['counts']['top_level_test_functions']=999
        fresh=AgentRuntime(rt.config)
        monkeypatch.setattr(fresh.history,'read_history',lambda session:mutated)
        with pytest.raises(Exception,match='hash|Hash'):
            resume_brokered_two_native_source_inspections_after_first_once(
                fresh,session_id=sid,first_source_path=first,second_source_path=second,
                lease_id='rb_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb',
                cancel_check=lambda:False,explicit_two_step_resume_opt_in=True,
                max_tool_tokens=128,max_final_tokens=128)
        assert len(server.sent)==1
        assert _all_history(rt,sid)[-1].payload['output']['counts']['top_level_test_functions']==2


def test_native_two_step_uncertain_sent_final_is_never_eligible_for_final_only_resume(
    make_config,tmp_path,monkeypatch,
):
    from swaag.runtime import AgentRuntime
    from swaag.native_multi_source_agent import resume_brokered_two_native_final_answer_only_once
    for err,server,rt,sid,first,second in run_local(
        make_config,tmp_path,monkeypatch,'final_no_done',
    ):
        assert isinstance(err,Exception)
        assert len(server.sent)==3
        events=_all_history(rt,sid)
        assert sum(e.event_type=='model_request_sent' for e in events)==3
        assert sum(e.event_type=='model_call_failed' for e in events)==1
        with pytest.raises(NativeToolCallProtocolError):
            resume_brokered_two_native_final_answer_only_once(
                AgentRuntime(rt.config),session_id=sid,first_source_path=first,
                second_source_path=second,lease_id='rb_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb',
                cancel_check=lambda:False,explicit_two_source_final_resume_opt_in=True,
                max_final_tokens=128)
        assert len(server.sent)==3


def test_final_structured_native_answer_cannot_swap_first_and_second_source_facts(
    make_config,tmp_path,monkeypatch,
):
    for result,server,rt,sid,first,second in run_local(
        make_config,tmp_path,monkeypatch,'swapped_source_facts',
    ):
        assert isinstance(result,NativeToolCallProtocolError)
        assert len(server.sent)==3
        rows=_all_history(rt,sid)
        assert sum(e.event_type=='model_request_sent' for e in rows)==3
        assert sum(e.event_type=='model_response_received' for e in rows)==3
        assert sum(e.event_type=='tool_result' for e in rows)==2
        evaluated=[e for e in rows if e.event_type=='completion_evaluated']
        assert len(evaluated)==1
        assert evaluated[0].payload['complete'] is False
        assert evaluated[0].payload['structured_final_json_shape_valid'] is True
        assert evaluated[0].payload['model_has_first_source_name_and_count'] is False
        assert evaluated[0].payload['model_has_second_source_name_and_count'] is False
        assert sum(e.event_type=='turn_finished' for e in rows)==0
        assert sum(e.event_type=='model_retry_scheduled' for e in rows)==0


@pytest.mark.parametrize('mode',['extra_final_field','duplicate_final_field','nonfinite_final_field'])
def test_native_final_rejects_unadvertised_duplicated_or_nonfinite_json_fields_without_retry(
    make_config,tmp_path,monkeypatch,mode,
):
    for result,server,rt,sid,first,second in run_local(
        make_config,tmp_path,monkeypatch,mode,
    ):
        assert isinstance(result,NativeToolCallProtocolError)
        assert len(server.sent)==3
        rows=_all_history(rt,sid)
        assert sum(e.event_type=='model_request_sent' for e in rows)==3
        assert sum(e.event_type=='tool_result' for e in rows)==2
        ev=[e for e in rows if e.event_type=='completion_evaluated']
        assert len(ev)==1 and ev[0].payload['complete'] is False
        assert ev[0].payload['structured_final_json_shape_valid'] is False
        assert sum(e.event_type=='turn_finished' for e in rows)==0
        assert sum(e.event_type=='model_retry_scheduled' for e in rows)==0
