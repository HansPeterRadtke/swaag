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
                                             'default_generation_settings':{'n_ctx':16384}})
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
                self.json({'tokens':list(range(state.n_tokens))});return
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


def run(make_config,tmp_path,monkeypatch,mode='good',cancel_after_two=False):
    first,second=files(tmp_path)
    with local_native_batch_provider() as (base,server):
        server.first=first;server.second=second;server.mode=mode
        rt=_runtime(make_config,tmp_path,base,tool='python_source_structure',stateful=True,roots=[tmp_path])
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
