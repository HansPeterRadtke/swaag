"""Two genuine local first-party SSE native calls in one provider response.

All models are a fresh loopback fixture. No Thor Qwen, accounts or downloads.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass,field
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import threading

import pytest

from swaag.native_loopback_agent import NativeBrokerAdmission
from swaag.native_batch_source_agent import (
    execute_brokered_native_two_source_batch_once,
    resume_brokered_native_two_source_batch_final_only,
)
from swaag.native_tool_protocol import NativeToolCallProtocolError
from tests.test_native_loopback_agent import _runtime,_all_history


@dataclass
class LocalBatchState:
    model_alias: str='test_loopback_model_origin_source'
    first: str=''
    second: str=''
    mode: str='good'
    requests: list[dict]=field(default_factory=list)
    n_tokens: int=95
    n_ctx: int=16384


@contextmanager
def local_native_batch_provider():
    state=LocalBatchState()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def json(self,obj,status=200):
            raw=json.dumps(obj).encode()
            self.send_response(status);self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(raw)));self.send_header('Connection','close')
            self.end_headers();self.wfile.write(raw);self.wfile.flush();self.close_connection=True
        def do_GET(self):
            if self.path=='/props':self.json({'model_alias':state.model_alias,'chat_template':'fixed_real_local_batch',
                                             'default_generation_settings':{'n_ctx':state.n_ctx}})
            elif self.path=='/slots':self.json([{'id':0,'is_processing':False}])
            else:self.json({},404)
        def do_POST(self):
            raw=self.rfile.read(int(self.headers.get('Content-Length','0')))
            data=json.loads(raw)
            if self.path=='/apply-template':
                roles=[m['role'] for m in data['messages']]
                assert roles in (['system','user'],['system','user','assistant','tool','tool'])
                self.json({'prompt':json.dumps(data,sort_keys=True)});return
            if self.path=='/tokenize':
                tokens=(1000 if state.mode=='final_context_overflow' and
                        'tool_call_id' in json.dumps(data) else state.n_tokens)
                self.json({'tokens':list(range(tokens))});return
            if self.path!='/v1/chat/completions':self.json({},404);return
            assert data.get('stream') is True and data['model']==state.model_alias
            state.requests.append(data)
            number=len(state.requests)
            if number==1:
                assert [m['role'] for m in data['messages']]==['system','user']
                assert data['tool_choice']=='required'
                assert [t['function']['name'] for t in data['tools']]==['python_source_structure']
                first=state.first
                second=state.second if state.mode!='wrong_second_path' else state.first
                ids=['call_batch_original_first_one','call_batch_original_second_two']
                if state.mode=='duplicate_id':ids[1]=ids[0]
                paths=[first,second]
                args=[json.dumps({'path':p},separators=(',',':')) for p in paths]
                frames=[]
                for i in range(2):
                    frames.append({'choices':[{'index':0,'delta':{'tool_calls':[{
                        'index':i,'id':ids[i],'type':'function',
                        'function':{'name':'python_source_structure','arguments':args[i][:len(args[i])//2]},
                    }]},'finish_reason':None}]})
                for i in range(2):
                    frames.append({'choices':[{'index':0,'delta':{'tool_calls':[{
                        'index':i,'function':{'arguments':args[i][len(args[i])//2:]},
                    }]},'finish_reason':None}]})
                frames.extend([
                    {'choices':[{'index':0,'delta':{},'finish_reason':'tool_calls'}]},
                    {'choices':[],'usage':{'prompt_tokens':state.n_tokens,'completion_tokens':58}},
                ])
            else:
                assert number==2
                assert 'tools' not in data and 'tool_choice' not in data
                messages=data['messages']
                assert [m['role'] for m in messages]==['system','user','assistant','tool','tool']
                assert [c['id'] for c in messages[2]['tool_calls']]==[
                    'call_batch_original_first_one','call_batch_original_second_two']
                assert messages[3]['tool_call_id']=='call_batch_original_first_one'
                assert messages[4]['tool_call_id']=='call_batch_original_second_two'
                a=json.loads(messages[3]['content'])
                b=json.loads(messages[4]['content'])
                ac=a['counts']['top_level_test_functions'];bc=b['counts']['top_level_test_functions']
                an=next(x['name'] for x in a['top_level_functions'] if x['name'].startswith('test_'))
                bn=next(x['name'] for x in b['top_level_functions'] if x['name'].startswith('test_'))
                if state.mode=='inaccurate_final':
                    answer={'first':{'count':bc,'first_test':bn},
                            'second':{'count':ac,'first_test':an},'combined_count':ac+bc}
                else:
                    answer={'first':{'count':ac,'first_test':an},
                            'second':{'count':bc,'first_test':bn},'combined_count':ac+bc}
                text=json.dumps(answer,separators=(',',':'))
                frames=[
                    {'choices':[{'index':0,'delta':{'content':text[:len(text)//2]},'finish_reason':None}]},
                    {'choices':[{'index':0,'delta':{'content':text[len(text)//2:]},'finish_reason':'stop'}]},
                    {'choices':[],'usage':{'prompt_tokens':state.n_tokens,'completion_tokens':43}},
                ]
            self.send_response(200);self.send_header('Content-Type','text/event-stream; charset=utf-8')
            self.send_header('Connection','close');self.end_headers()
            for frame in frames:
                self.wfile.write(('data: '+json.dumps(frame)+'\n\n').encode());self.wfile.flush()
            if not (state.mode=='first_no_done' and number==1 or
                    state.mode=='final_no_done' and number==2):
                self.wfile.write(b'data: [DONE]\n\n')
            self.wfile.flush();self.close_connection=True
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    t=threading.Thread(target=server.serve_forever,daemon=True);t.start()
    try:yield 'http://127.0.0.1:'+str(server.server_port),state
    finally:server.shutdown();server.server_close();t.join(timeout=2)


def files(tmp_path):
    first=tmp_path/'first_read.py';second=tmp_path/'second_read.py'
    first.write_text('def test_hello():\n    pass\n\ndef test_world():\n    pass\n')
    second.write_text('def test_aaa():\n    pass\n\ndef test_bbb():\n    pass\n\ndef helper():\n    pass\n')
    return str(first),str(second)


def run(make_config,tmp_path,monkeypatch,mode='good',cancel_after_two=False,
        deny_second_during_tool=False,revoke_permissions_before_provider=False,
        second_preflight_issue=None):
    first,second=files(tmp_path)
    if second_preflight_issue=='missing':
        Path(second).unlink()
    elif second_preflight_issue=='oversized':
        Path(second).write_bytes(b'# oversized original source input\n'+b'#'*(2_000_000+1))
    elif second_preflight_issue=='symlink_escape':
        outside=tmp_path.parent/(tmp_path.name+'-not-permitted.py')
        outside.write_text('def test_external():\n    pass\n')
        Path(second).unlink()
        Path(second).symlink_to(outside)
    elif second_preflight_issue=='same_file_symlink':
        Path(second).unlink()
        Path(second).symlink_to(first)
    elif second_preflight_issue=='same_file_hardlink':
        import os
        Path(second).unlink()
        os.link(first,second)
    with local_native_batch_provider() as (base,server):
        server.first=first;server.second=second;server.mode=mode
        if mode=='first_context_overflow':
            server.n_ctx=1024;server.n_tokens=1000
        elif mode=='final_context_overflow':
            server.n_ctx=1024
        rt=_runtime(make_config,tmp_path,base,tool='python_source_structure',stateful=True,roots=[tmp_path])
        if revoke_permissions_before_provider:
            rt.config.tools.allow_side_effect_tools=True
        if deny_second_during_tool:
            actual=rt.tools.execute_prepared
            def deny_only_second_original_tool(tool,context,invocation):
                if invocation.validated_input.get('path')==second:
                    raise OSError('Controlled source-read error after first real tool')
                return actual(tool,context,invocation)
            monkeypatch.setattr(rt.tools,'execute_prepared',deny_only_second_original_tool)
        permit=NativeBrokerAdmission(owner='owner-20261128-swaag-core',
            lease_id='rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
            model_alias=server.model_alias,base_url=base,verified_at='private_local_test_only')
        monkeypatch.setattr('swaag.native_batch_source_agent.verify_shared_broker_admission',
                            lambda *args,**kwargs:permit)
        monkeypatch.setattr('swaag.native_loopback_agent._native_model_root',lambda *a,**kw:base)
        monkeypatch.setattr('swaag.native_batch_source_agent._native_model_root',lambda *a,**kw:base)
        session=rt.create_or_load_session()
        user=f'Inspect first {first}, then second {second}; output both test counts/first names and combined as strict JSON.'
        def cancel():
            if not cancel_after_two:return False
            return sum(x.event_type=='tool_result' for x in rt.history.read_history(session.session_id))==2
        try:
            answer=execute_brokered_native_two_source_batch_once(
                rt,session_id=session.session_id,user_request=user,
                first_source_path=first,second_source_path=second,
                lease_id=permit.lease_id,cancel_check=cancel,
                explicit_native_batch_opt_in=True,max_tool_tokens=256,max_final_tokens=256)
        except Exception as exc:answer=exc
        yield answer,server,rt,session.session_id,first,second


def test_one_actual_provider_batch_with_two_real_permissioned_source_tools_and_final_role_messages(make_config,tmp_path,monkeypatch):
    for answer,server,rt,session,first,second in run(make_config,tmp_path,monkeypatch):
        if isinstance(answer,Exception):raise answer
        assert len(server.requests)==2
        assert answer.real_model_requests==2 and answer.registered_read_only_tools_executed==2
        assert len(set(answer.actual_provider_function_id_hashes))==2
        assert json.loads(answer.final_assistant_text)['combined_count']==4
        rows=_all_history(rt,session)
        assert sum(x.event_type=='model_request_sent' for x in rows)==2
        assert sum(x.event_type=='model_response_received' for x in rows)==2
        assert sum(x.event_type=='tool_called' for x in rows)==2
        assert sum(x.event_type=='tool_result' for x in rows)==2
        assert sum(x.event_type=='file_read_requested' for x in rows)==2
        assert sum(x.event_type=='filesystem_read' for x in rows)==2
        assert sum(x.event_type=='turn_finished' for x in rows)==1
        assert [x['role'] for x in server.requests[-1]['messages']]==['system','user','assistant','tool','tool']
        with pytest.raises(NativeToolCallProtocolError):
            execute_brokered_native_two_source_batch_once(
                rt,session_id=session,user_request=server.requests[0]['messages'][1]['content'],
                first_source_path=first,second_source_path=second,
                lease_id='rb_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb',
                cancel_check=lambda:False,explicit_native_batch_opt_in=True)
        assert len(server.requests)==2


@pytest.mark.parametrize('mode',['wrong_second_path','duplicate_id','first_no_done'])
def test_batch_first_native_provider_invalid_response_never_executes_any_source_tool(make_config,tmp_path,monkeypatch,mode):
    for answer,server,rt,session,first,second in run(make_config,tmp_path,monkeypatch,mode):
        assert isinstance(answer,Exception)
        rows=_all_history(rt,session)
        assert len(server.requests)==1
        assert sum(e.event_type=='model_request_sent' for e in rows)==1
        assert sum(e.event_type=='tool_called' for e in rows)==0
        assert sum(e.event_type=='tool_result' for e in rows)==0
        assert sum(e.event_type=='model_call_failed' for e in rows)==1
        assert sum(e.event_type=='model_retry_scheduled' for e in rows)==0
        assert sum(e.event_type=='turn_finished' for e in rows)==0


def test_native_batch_wrong_final_file_mapping_fails_durable_source_evaluation_without_retry(make_config,tmp_path,monkeypatch):
    for answer,server,rt,session,first,second in run(make_config,tmp_path,monkeypatch,'inaccurate_final'):
        assert isinstance(answer,NativeToolCallProtocolError)
        rows=_all_history(rt,session)
        assert len(server.requests)==2
        assert sum(e.event_type=='tool_called' for e in rows)==2
        assert sum(e.event_type=='model_response_received' for e in rows)==2
        status=[e for e in rows if e.event_type=='completion_evaluated']
        assert len(status)==1 and status[0].payload['complete'] is False
        assert sum(e.event_type=='turn_finished' for e in rows)==0
        assert sum(e.event_type=='model_retry_scheduled' for e in rows)==0


def test_batch_cancel_after_both_real_source_results_then_resume_only_unsent_final(make_config,tmp_path,monkeypatch):
    from swaag.runtime import AgentRuntime
    for error,server,rt,session,first,second in run(make_config,tmp_path,monkeypatch,cancel_after_two=True):
        assert isinstance(error,NativeToolCallProtocolError)
        original=_all_history(rt,session)
        assert original[-1].event_type=='tool_result'
        assert len(server.requests)==1
        resumed=resume_brokered_native_two_source_batch_final_only(
            AgentRuntime(rt.config),session_id=session,
            first_source_path=first,second_source_path=second,
            lease_id='rb_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb',
            cancel_check=lambda:False,
            explicit_native_batch_final_resume_opt_in=True,max_final_tokens=256)
        assert resumed.real_model_requests==2
        assert len(server.requests)==2
        final=_all_history(rt,session)
        assert [e.hash for e in final[:len(original)]]==[e.hash for e in original]
        assert sum(e.event_type=='tool_called' for e in final)==2
        assert sum(e.event_type=='turn_finished' for e in final)==1
        with pytest.raises(NativeToolCallProtocolError):
            resume_brokered_native_two_source_batch_final_only(
                AgentRuntime(rt.config),session_id=session,
                first_source_path=first,second_source_path=second,
                lease_id='rb_cccccccccccccccccccccccccccccccc',
                cancel_check=lambda:False,explicit_native_batch_final_resume_opt_in=True)
        assert len(server.requests)==2


def test_native_batch_uncertain_final_provider_stream_never_retries(make_config,tmp_path,monkeypatch):
    from swaag.runtime import AgentRuntime
    for error,server,rt,session,first,second in run(make_config,tmp_path,monkeypatch,'final_no_done'):
        assert isinstance(error,Exception)
        rows=_all_history(rt,session)
        assert len(server.requests)==2
        assert sum(e.event_type=='tool_called' for e in rows)==2
        assert sum(e.event_type=='model_request_sent' for e in rows)==2
        assert sum(e.event_type=='model_call_failed' for e in rows)==1
        with pytest.raises(NativeToolCallProtocolError):
            resume_brokered_native_two_source_batch_final_only(
                AgentRuntime(rt.config),session_id=session,
                first_source_path=first,second_source_path=second,
                lease_id='rb_cccccccccccccccccccccccccccccccc',
                cancel_check=lambda:False,explicit_native_batch_final_resume_opt_in=True)
        assert len(server.requests)==2


def test_second_registered_native_batch_tool_failure_retains_first_result_and_does_not_run_final(
    make_config,tmp_path,monkeypatch,
):
    for result,server,rt,sid,first,second in run(
        make_config,tmp_path,monkeypatch,deny_second_during_tool=True,
    ):
        assert isinstance(result,NativeToolCallProtocolError)
        assert len(server.requests)==1
        rows=_all_history(rt,sid)
        assert sum(e.event_type=='model_request_sent' for e in rows)==1
        assert sum(e.event_type=='model_response_received' for e in rows)==1
        assert sum(e.event_type=='tool_called' for e in rows)==2
        assert sum(e.event_type=='tool_result' for e in rows)==1
        assert sum(e.event_type=='tool_error' for e in rows)==1
        assert rows[-1].event_type=='tool_error'
        assert sum(e.event_type=='turn_finished' for e in rows)==0
        with pytest.raises(NativeToolCallProtocolError):
            execute_brokered_native_two_source_batch_once(
                rt,session_id=sid,user_request=server.requests[0]['messages'][1]['content'],
                first_source_path=first,second_source_path=second,
                lease_id='rb_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb',
                cancel_check=lambda:False,explicit_native_batch_opt_in=True)
        assert len(server.requests)==1


def test_batch_source_authority_revoked_before_model_post_never_executes_model_or_tool(
    make_config,tmp_path,monkeypatch,
):
    for result,server,rt,sid,first,second in run(
        make_config,tmp_path,monkeypatch,revoke_permissions_before_provider=True,
    ):
        assert isinstance(result,NativeToolCallProtocolError)
        assert len(server.requests)==0
        assert sum(e.event_type=='model_request_sent' for e in _all_history(rt,sid))==0
        assert sum(e.event_type=='tool_called' for e in _all_history(rt,sid))==0


def test_native_batch_complete_two_tool_source_rejects_tampered_event_before_final_resume(
    make_config,tmp_path,monkeypatch,
):
    from copy import deepcopy
    from swaag.runtime import AgentRuntime
    for result,server,rt,sid,first,second in run(
        make_config,tmp_path,monkeypatch,cancel_after_two=True,
    ):
        assert isinstance(result,NativeToolCallProtocolError)
        original=_all_history(rt,sid)
        assert len(server.requests)==1 and original[-1].event_type=='tool_result'
        new_runtime=AgentRuntime(rt.config)
        wrong=deepcopy(original)
        wrong[-1].payload['output']['counts']['top_level_test_functions']=999
        monkeypatch.setattr(new_runtime.history,'read_history',lambda session:wrong)
        with pytest.raises(Exception,match='hash|Hash'):
            resume_brokered_native_two_source_batch_final_only(
                new_runtime,session_id=sid,first_source_path=first,
                second_source_path=second,
                lease_id='rb_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb',
                cancel_check=lambda:False,
                explicit_native_batch_final_resume_opt_in=True)
        assert len(server.requests)==1
        assert _all_history(rt,sid)[-1].payload['output']['counts']['top_level_test_functions']==2


def test_native_batch_completed_source_revoked_tool_authority_denies_final_resume(
    make_config,tmp_path,monkeypatch,
):
    from swaag.runtime import AgentRuntime
    for result,server,rt,sid,first,second in run(
        make_config,tmp_path,monkeypatch,cancel_after_two=True,
    ):
        assert isinstance(result,NativeToolCallProtocolError)
        assert len(server.requests)==1
        cfg=rt.config
        cfg.tools.allow_side_effect_tools=True
        with pytest.raises(NativeToolCallProtocolError,match='permission|scope|registered'):
            resume_brokered_native_two_source_batch_final_only(
                AgentRuntime(cfg),session_id=sid,first_source_path=first,
                second_source_path=second,
                lease_id='rb_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb',
                cancel_check=lambda:False,
                explicit_native_batch_final_resume_opt_in=True)
        assert len(server.requests)==1


def test_prior_default_one_source_adapter_rejects_two_valid_model_native_calls_but_records_precise_failure_evidence(
    make_config,tmp_path,monkeypatch,
):
    from swaag.native_loopback_agent import execute_native_readonly_loopback_once
    first,second=files(tmp_path)
    with local_native_batch_provider() as (base,server):
        server.first=first;server.second=second
        runtime=_runtime(make_config,tmp_path,base,
            tool='python_source_structure',stateful=True,roots=[tmp_path])
        sess=runtime.create_or_load_session()
        with pytest.raises(NativeToolCallProtocolError,match='unadvertised/multiple'):
            execute_native_readonly_loopback_once(
                runtime,session_id=sess.session_id,
                user_request=f'Read first {first}, second {second}',
                function_name='python_source_structure',native_execution_opt_in=True,
                cancel_check=lambda:False,max_output_tokens=256)
        assert len(server.requests)==1
        events=_all_history(runtime,sess.session_id)
        assert sum(e.event_type=='model_request_sent' for e in events)==1
        assert sum(e.event_type=='model_call_failed' for e in events)==1
        assert sum(e.event_type=='tool_called' for e in events)==0
        assert sum(e.event_type=='tool_result' for e in events)==0
        failure=next(e.payload for e in events if e.event_type=='model_call_failed')
        assert failure['provider_native_completed_function_count']==2
        assert failure['provider_native_function_names']==[
            'python_source_structure','python_source_structure']
        assert failure['provider_native_finish_reason']=='tool_calls'
        assert failure['provider_native_sse_done_received'] is True
        assert failure['provider_native_prompt_tokens_reported']==server.n_tokens
        assert failure['provider_native_completion_tokens_reported']==58
        assert failure['provider_native_transport_elapsed_seconds']>=0
        assert failure['model_http_request_sent'] is True
        assert failure['automatic_retry_suppressed'] is True
        assert failure['provider_effect_uncertain'] is True
        with pytest.raises(NativeToolCallProtocolError,match='never replay'):
            execute_native_readonly_loopback_once(
                runtime,session_id=sess.session_id,
                user_request=f'Read first {first}, second {second}',
                function_name='python_source_structure',native_execution_opt_in=True,
                cancel_check=lambda:False,max_output_tokens=256)
        assert len(server.requests)==1


def test_native_batch_resume_status_is_local_read_only_before_and_after_final(
    make_config,tmp_path,monkeypatch,
):
    from swaag.native_recovery_status import inspect_native_batch_final_resume_source
    from swaag.runtime import AgentRuntime
    from swaag.cli import _parse_history_args
    assert _parse_history_args(['native-batch-resume-status','native_batch_session'])==(
        'native-batch-resume-status','native_batch_session','')
    for error,server,rt,sid,first,second in run(
        make_config,tmp_path,monkeypatch,cancel_after_two=True,
    ):
        assert isinstance(error,NativeToolCallProtocolError)
        assert len(server.requests)==1
        source=next((rt.config.sessions.root/sid).glob('complete_history.jsonl'))
        original=source.read_bytes()
        report=inspect_native_batch_final_resume_source(AgentRuntime(rt.config),sid)
        assert report['source_eligible'] is True,report
        assert report['status']=='source_eligible_requires_fresh_admission'
        assert report['model_request_count']==1
        assert report['registered_tool_result_count']==2
        assert len(report['prior_result_hashes'])==2
        assert report['performs_model_requests'] is False
        assert report['executes_tools'] is False
        assert source.read_bytes()==original
        assert len(server.requests)==1
        answer=resume_brokered_native_two_source_batch_final_only(
            AgentRuntime(rt.config),session_id=sid,
            first_source_path=first,second_source_path=second,
            lease_id='rb_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb',
            cancel_check=lambda:False,explicit_native_batch_final_resume_opt_in=True,
            max_final_tokens=256,
        )
        assert answer.real_model_requests==2
        assert len(server.requests)==2
        completed=inspect_native_batch_final_resume_source(AgentRuntime(rt.config),sid)
        assert completed['source_eligible'] is False
        assert completed['model_request_count']==2
        assert completed['status']=='not_eligible'
        assert len(server.requests)==2


def test_native_batch_status_denies_corrupted_or_unknown_provider_function_name_without_tool_effect(
    make_config,tmp_path,monkeypatch,
):
    from copy import deepcopy
    from swaag.native_recovery_status import inspect_native_batch_final_resume_source
    from swaag.runtime import AgentRuntime
    for err,server,rt,sid,first,second in run(
        make_config,tmp_path,monkeypatch,cancel_after_two=True,
    ):
        assert isinstance(err,NativeToolCallProtocolError)
        original=_all_history(rt,sid)
        altered=deepcopy(original)
        accepted=next(e for e in altered if e.event_type=='model_response_received')
        accepted.payload['provider_native_tool_fragments'][0]['function']['name']='dangerous_unregistered'
        fresh=AgentRuntime(rt.config)
        monkeypatch.setattr(fresh.history,'read_history',lambda session:altered)
        report=inspect_native_batch_final_resume_source(fresh,sid)
        assert report['source_eligible'] is False
        assert report['status']=='not_eligible'
        assert len(server.requests)==1
        assert _all_history(rt,sid)[-1].event_type=='tool_result'


def test_native_batch_readonly_CLI_from_fresh_process_never_sends_model_or_replays_tool(
    make_config,tmp_path,monkeypatch,
):
    """Actual CLI process reopens exact original hash-linked batch result."""
    import subprocess,sys,hashlib
    from swaag.runtime import AgentRuntime
    first,second=files(tmp_path)
    with local_native_batch_provider() as (base,server):
        server.first=first;server.second=second
        rt=_runtime(make_config,tmp_path,base,
            tool='python_source_structure',stateful=True,roots=[tmp_path])
        permit=NativeBrokerAdmission(owner='owner-20261128-swaag-core',
            lease_id='rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
            model_alias=server.model_alias,base_url=base,
            verified_at='fixture_only')
        monkeypatch.setattr('swaag.native_batch_source_agent.verify_shared_broker_admission',
                            lambda *a,**k:permit)
        monkeypatch.setattr('swaag.native_loopback_agent._native_model_root',lambda *a,**k:base)
        monkeypatch.setattr('swaag.native_batch_source_agent._native_model_root',lambda *a,**k:base)
        state=rt.create_or_load_session()
        user=f'Inspect {first} and {second}; use both real sources.'
        def cancel_when_read_results_completed():
            return sum(e.event_type=='tool_result' for e in rt.history.read_history(state.session_id))>=2
        with pytest.raises(NativeToolCallProtocolError):
            execute_brokered_native_two_source_batch_once(
                rt,session_id=state.session_id,user_request=user,
                first_source_path=first,second_source_path=second,
                lease_id=permit.lease_id,cancel_check=cancel_when_read_results_completed,
                explicit_native_batch_opt_in=True,max_tool_tokens=256,max_final_tokens=256)
        assert len(server.requests)==1
        journal=next((rt.config.sessions.root/state.session_id).glob('complete_history.jsonl'))
        before=hashlib.sha256(journal.read_bytes()).hexdigest()
        config=tmp_path/'cli_source_only.toml'
        config.write_text(
            f'[model]\nbase_url = {json.dumps(base+"/v1")}\n'
            f'completion_endpoint = "/chat/completions"\n'
            f'profile_name = {json.dumps(server.model_alias)}\n'
            f'provider_name = "llama.cpp"\ncache_enabled = false\nmax_retries = 0\n'
            f'[sessions]\nroot = {json.dumps(str(rt.config.sessions.root))}\n'
            f'[agent_data]\nroot = {json.dumps(str(tmp_path/"cli-state"))}\n'
            f'[tools]\nenabled = ["python_source_structure"]\n'
            f'read_roots = [{json.dumps(str(tmp_path))}]\n'
            f'allow_stateful_tools = true\nallow_side_effect_tools = false\n'
            f'[logging]\nfile_path = {json.dumps(str(tmp_path/"cli-only-operations.jsonl"))}\n'
        )
        proc=subprocess.run([sys.executable,'-m','swaag','--config',str(config),
                             'history','native-batch-resume-status',state.session_id],
                            capture_output=True,text=True,timeout=18)
        assert proc.returncode==0,proc.stderr
        state_report=json.loads(proc.stdout)
        assert state_report['source_eligible'] is True
        assert state_report['model_request_count']==1
        assert state_report['registered_tool_result_count']==2
        assert state_report['modifies_original_history'] is False
        assert len(server.requests)==1
        assert hashlib.sha256(journal.read_bytes()).hexdigest()==before
        result=resume_brokered_native_two_source_batch_final_only(
            AgentRuntime(rt.config),session_id=state.session_id,
            first_source_path=first,second_source_path=second,
            lease_id='rb_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb',
            cancel_check=lambda:False,explicit_native_batch_final_resume_opt_in=True,
            max_final_tokens=256)
        assert result.real_model_requests==2 and len(server.requests)==2
        proc=subprocess.run([sys.executable,'-m','swaag','--config',str(config),
                             'history','native-batch-resume-status',state.session_id],
                            capture_output=True,text=True,timeout=18)
        assert proc.returncode==3,proc.stderr
        completed=json.loads(proc.stdout)
        assert completed['source_eligible'] is False
        assert completed['model_request_count']==2
        assert len(server.requests)==2


@pytest.mark.parametrize('tamper_kind',['false_file_text','wrong_permissioned_read_path'])
def test_rehashed_original_batch_read_event_cannot_authorize_fresh_final_model_post(
    make_config,tmp_path,monkeypatch,tamper_kind,
):
    """Hash-valid local forged event chains cannot forge a real source read.

    The prior original remains unchanged; the fake original source is only
    supplied in a separate read-only runtime and never submitted to Qwen.
    """
    from copy import deepcopy
    from swaag.events import compute_event_hash,verify_event_integrity
    from swaag.runtime import AgentRuntime
    for error,server,rt,sid,first,second in run(
        make_config,tmp_path,monkeypatch,cancel_after_two=True,
    ):
        assert isinstance(error,NativeToolCallProtocolError)
        pristine=_all_history(rt,sid)
        assert pristine[-1].event_type=='tool_result' and len(server.requests)==1
        fake=deepcopy(pristine)
        reads=[e for e in fake if e.event_type=='filesystem_read']
        assert len(reads)==2
        if tamper_kind=='false_file_text':
            old_text=reads[0].payload['text']
            assert 'def test_' in old_text
            reads[0].payload['text']='# forged source read\n'+old_text
            reads[0].payload['size_chars']=len(reads[0].payload['text'])
        elif tamper_kind=='wrong_permissioned_read_path':
            reads[1].payload['path']=first
        original_to_new={}
        previous=None
        def remap_refs(value):
            if isinstance(value,str):return original_to_new.get(value,value)
            if isinstance(value,dict):return {k:remap_refs(v) for k,v in value.items()}
            if isinstance(value,list):return [remap_refs(v) for v in value]
            return value
        for event in fake:
            before=event.hash
            event.prev_hash=previous
            event.payload=remap_refs(event.payload)
            event.metadata=remap_refs(event.metadata)
            event.hash=compute_event_hash(event)
            original_to_new[before]=event.hash
            verify_event_integrity(event,previous)
            previous=event.hash
        fresh=AgentRuntime(rt.config)
        monkeypatch.setattr(fresh.history,'read_history',lambda session:fake)
        with pytest.raises(NativeToolCallProtocolError,
                           match='permissioned file-read bytes or order'):
            resume_brokered_native_two_source_batch_final_only(
                fresh,session_id=sid,first_source_path=first,
                second_source_path=second,
                lease_id='rb_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb',
                cancel_check=lambda:False,
                explicit_native_batch_final_resume_opt_in=True,
                max_final_tokens=256,
            )
        assert len(server.requests)==1
        assert [e.hash for e in _all_history(rt,sid)]==[e.hash for e in pristine]


@pytest.mark.parametrize('source_lie',['fabricated_test_count','fabricated_first_test_name'])
def test_rehashed_native_batch_tool_AST_facts_cannot_authorize_final_after_original_read(
    make_config,tmp_path,monkeypatch,source_lie,
):
    """Even a perfectly chained local journal must match the read text AST.

    Source bytes are genuine, but the stored registered tool output is
    deliberately falsified in a COPY of the original history. This has no
    model/tool effect and never edits or retries the real original.
    """
    from copy import deepcopy
    from swaag.events import compute_event_hash,verify_event_integrity
    from swaag.runtime import AgentRuntime
    for error,server,rt,sid,first,second in run(
        make_config,tmp_path,monkeypatch,cancel_after_two=True,
    ):
        assert isinstance(error,NativeToolCallProtocolError)
        original=_all_history(rt,sid)
        assert original[-1].event_type=='tool_result' and len(server.requests)==1
        fake=deepcopy(original)
        victim=next(e for e in fake if e.event_type=='tool_result')
        if source_lie=='fabricated_test_count':
            victim.payload['output']['counts']['top_level_test_functions']+=1
        else:
            victim.payload['output']['top_level_functions'][0]['name']='test_fabricated_source_function'
        mapping={};previous=None
        def remap(value):
            if isinstance(value,str):return mapping.get(value,value)
            if isinstance(value,dict):return {k:remap(v) for k,v in value.items()}
            if isinstance(value,list):return [remap(v) for v in value]
            return value
        for e in fake:
            original_hash=e.hash
            e.prev_hash=previous
            e.payload=remap(e.payload)
            e.metadata=remap(e.metadata)
            e.hash=compute_event_hash(e)
            mapping[original_hash]=e.hash
            verify_event_integrity(e,previous)
            previous=e.hash
        resumed=AgentRuntime(rt.config)
        monkeypatch.setattr(resumed.history,'read_history',lambda session:fake)
        with pytest.raises(NativeToolCallProtocolError,
                           match='AST facts do not match permissioned source text'):
            resume_brokered_native_two_source_batch_final_only(
                resumed,session_id=sid,first_source_path=first,
                second_source_path=second,lease_id='rb_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb',
                cancel_check=lambda:False,
                explicit_native_batch_final_resume_opt_in=True,
                max_final_tokens=256,
            )
        assert len(server.requests)==1
        assert [e.hash for e in _all_history(rt,sid)]==[e.hash for e in original]


@pytest.mark.parametrize('issue',['missing','oversized','symlink_escape',
                                   'same_file_symlink','same_file_hardlink'])
def test_native_batch_preflights_both_existing_permitted_source_files_before_first_tool(
    make_config,tmp_path,monkeypatch,issue,
):
    for failure,provider,runtime,session,first,second in run(
        make_config,tmp_path,monkeypatch,second_preflight_issue=issue,
    ):
        assert isinstance(failure,NativeToolCallProtocolError)
        assert len(provider.requests)==1  # original model request was sent once
        events=_all_history(runtime,session)
        assert sum(e.event_type=='model_request_sent' for e in events)==1
        assert sum(e.event_type=='model_response_received' for e in events)==1
        # A refused second source should never cause a speculative first read.
        assert sum(e.event_type=='tool_called' for e in events)==0
        assert sum(e.event_type=='tool_result' for e in events)==0
        assert sum(e.event_type=='filesystem_read' for e in events)==0
        assert sum(e.event_type=='turn_finished' for e in events)==0
        denied=[e for e in events if e.event_type=='tool_preflight_denied']
        assert len(denied)==1
        refusal=denied[0].payload
        assert events[-1].hash==denied[0].hash
        assert refusal['registered_tool_attempts']==0
        assert refusal['native_tool_call_count']==2
        assert refusal['automatic_retry_suppressed'] is True
        assert refusal['source_model_response_event_hash']==next(
            e.hash for e in events if e.event_type=='model_response_received')
        assert 'path' not in json.dumps(refusal).lower()
        if issue in ('same_file_symlink','same_file_hardlink'):
            assert refusal['denial_code']=='source_same_physical_file_or_changed'
        else:
            assert refusal['denial_code']=='source_missing_escaping_or_oversized'
        restored=runtime.history.rebuild_from_history(session)
        assert restored.metrics.failure_counts[
            'native_batch_preflight:'+refusal['denial_code']]==1
        from swaag.runtime import AgentRuntime
        from swaag.native_recovery_status import inspect_native_batch_final_resume_source
        reopened=AgentRuntime(runtime.config)
        before_hashes=[e.hash for e in reopened.history.read_history(session)]
        status=inspect_native_batch_final_resume_source(reopened,session)
        assert status['status']=='not_eligible'
        assert status['reason']=='native_batch_source_preflight_denied'
        assert status['denial_code']==refusal['denial_code']
        assert status['original_model_request_not_replayable'] is True
        assert status['new_source_task_required'] is True
        assert status['registered_tool_result_count']==0
        assert status['model_request_count']==1
        assert status['performs_model_requests'] is False
        assert status['executes_tools'] is False
        assert [e.hash for e in reopened.history.read_history(session)]==before_hashes
        with pytest.raises(NativeToolCallProtocolError):
            execute_brokered_native_two_source_batch_once(
                runtime,session_id=session,
                user_request=provider.requests[0]['messages'][1]['content'],
                first_source_path=first,second_source_path=second,
                lease_id='rb_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb',
                cancel_check=lambda:False,explicit_native_batch_opt_in=True)
        assert len(provider.requests)==1


def test_native_batch_initial_exact_source_token_overflow_never_sends_model_or_runs_tool(
    make_config,tmp_path,monkeypatch,
):
    for err,server,rt,sid,first,second in run(
        make_config,tmp_path,monkeypatch,mode='first_context_overflow',
    ):
        assert isinstance(err,NativeToolCallProtocolError)
        assert 'context cannot fit' in str(err)
        assert len(server.requests)==0
        source=_all_history(rt,sid)
        assert sum(e.event_type=='model_request_sent' for e in source)==0
        assert sum(e.event_type=='tool_called' for e in source)==0
        assert sum(e.event_type=='turn_finished' for e in source)==0


def test_native_batch_final_exact_source_token_overflow_preserves_real_tools_without_final_send(
    make_config,tmp_path,monkeypatch,
):
    from swaag.native_recovery_status import inspect_native_batch_final_resume_source
    from swaag.runtime import AgentRuntime
    for err,server,rt,sid,first,second in run(
        make_config,tmp_path,monkeypatch,mode='final_context_overflow',
    ):
        assert isinstance(err,NativeToolCallProtocolError)
        assert 'context cannot fit' in str(err)
        assert len(server.requests)==1
        source=_all_history(rt,sid)
        assert source[-1].event_type=='tool_result'
        assert sum(e.event_type=='model_request_sent' for e in source)==1
        assert sum(e.event_type=='model_response_received' for e in source)==1
        assert sum(e.event_type=='tool_called' for e in source)==2
        assert sum(e.event_type=='tool_result' for e in source)==2
        assert sum(e.event_type=='turn_finished' for e in source)==0
        assert sum(e.event_type=='model_retry_scheduled' for e in source)==0
        eligibility=inspect_native_batch_final_resume_source(AgentRuntime(rt.config),sid)
        assert eligibility['source_eligible'] is True,eligibility
        assert eligibility['model_request_count']==1
        assert eligibility['registered_tool_result_count']==2
        assert eligibility['requires_new_active_broker_and_project_exchange_admission'] is True
        assert len(server.requests)==1
