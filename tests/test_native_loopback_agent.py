"""Real localhost HTTP SSE plus real permissioned SWAAG read-only tool.

The model server is a fresh private ThreadingHTTPServer on loopback ONLY.
No Thor/Qwen inference, model downloads, provider accounts, browser or other
network service is contacted. Source/original events are independently read.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import hashlib
import json
from pathlib import Path
import threading
import time
from typing import Iterator

import pytest

from swaag.native_loopback_agent import (
    execute_native_readonly_loopback_once,
    execute_native_readonly_loopback_round_trip_once,
    NativeReadOnlyRoundTrip,
)
from swaag.native_tool_protocol import NativeToolCallProtocolError
from swaag.model import LlamaCppClient
from swaag.runtime import AgentRuntime
from swaag.events import verify_event_integrity


@dataclass
class SourceState:
    model_alias: str = 'test_loopback_model_origin_source'
    mode: str = 'calculator'
    expression: str = '17+25'
    source_path: str = ''
    n_ctx: int = 16384
    n_tokens: int = 90
    http_completions: int = 0
    props_reads: int = 0
    # Every original local model server must retain ONLY its own source frames.
    # Mutable class-level fields leaked preceding test request histories into
    # later tests when several source suites ran in the same Python process.
    requested: list[dict] = field(default_factory=list)
    metadata: list[str] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)
    def observe(self,kind,request):
        with self.lock:
            self.metadata.append(kind)
            if kind=='completion':
                self.http_completions+=1
                self.requested.append(request)


@contextmanager
def local_native_provider() -> Iterator[tuple[str,SourceState]]:
    state=SourceState()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def respond_json(self,data,status=200):
            raw=json.dumps(data,ensure_ascii=True).encode()
            self.send_response(status);self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(raw)))
            self.send_header('Connection','close');self.end_headers()
            self.wfile.write(raw);self.wfile.flush();self.close_connection=True
        def do_GET(self):
            if self.path=='/props':
                state.observe('props',{})
                state.props_reads+=1
                template=('synthetic_changed_native_template_v2'
                          if state.mode=='template_changes' and state.props_reads>=2
                          else 'synthetic_template_unchanging_native_source_v1')
                self.respond_json({'model_alias':state.model_alias,
                    'chat_template':template,
                    'default_generation_settings':{'n_ctx':state.n_ctx}})
            elif self.path=='/slots':
                self.respond_json([{'id':0,'is_processing':False}])
            else:self.respond_json({},status=404)
        def do_POST(self):
            raw=self.rfile.read(int(self.headers.get('Content-Length','0')))
            data=json.loads(raw)
            if self.path=='/apply-template':
                state.observe('template',data)
                if 'tools' in data:
                    assert data['tool_choice']=='required' and len(data['tools'])==1
                    assert len(data['messages'])==2
                else:
                    assert 'tool_choice' not in data
                    assert [x['role'] for x in data['messages']]==['system','user','assistant','tool']
                    assistant=data['messages'][2]
                    result=data['messages'][3]
                    assert assistant['tool_calls'][0]['id']==result['tool_call_id']
                    assert json.loads(result['content'])
                rendered=('x'*1_060_000 if state.mode=='oversized_template'
                          else json.dumps(data,sort_keys=True))
                self.respond_json({'prompt':rendered})
                return
            if self.path=='/tokenize':
                state.observe('tokenize',data)
                if state.mode=='tokenizer_redirect':
                    self.send_response(302)
                    self.send_header('Location','https://outside-model.invalid/tokenize')
                    self.send_header('Content-Length','0')
                    self.send_header('Connection','close')
                    self.end_headers();self.close_connection=True
                    return
                token_count=(4090 if state.mode=='final_overflow' and 'tool_call_id' in data.get('content','')
                             else state.n_tokens)
                if state.mode=='token_ids_only':
                    self.respond_json({'tokens':list(range(token_count))})
                elif state.mode=='token_ids_and_matching_count':
                    self.respond_json({'tokens':list(range(token_count)),
                                       'n_tokens':token_count})
                elif state.mode=='token_ids_and_conflicting_count':
                    self.respond_json({'tokens':list(range(token_count)),
                                       'n_tokens':token_count+1})
                elif state.mode=='token_ids_invalid':
                    self.respond_json({'tokens':[1,True,3]})
                elif state.mode=='token_ids_empty':
                    self.respond_json({'tokens':[]})
                else:
                    self.respond_json({'n_tokens':(
                        'untrusted' if state.mode=='token_count_invalid' else token_count)})
                return
            if self.path!='/v1/chat/completions':
                self.respond_json({},status=404);return
            state.observe('completion',data)
            assert data['stream'] is True
            if 'tools' not in data:
                assert 'tool_choice' not in data
                assert [x['role'] for x in data['messages']]==['system','user','assistant','tool']
                assert data['messages'][2]['tool_calls'][0]['id']==data['messages'][3]['tool_call_id']
                result=json.loads(data['messages'][3]['content'])
                if state.mode=='final_error':
                    lines=[{'error':'Synthetic native second model request failed after accepted original tool result'}]
                elif state.mode=='final_model_calls_tool':
                    lines=[{'choices':[{'index':0,'delta':{'tool_calls':[
                        {'index':0,'id':'call_unoffered_second_tool','type':'function',
                         'function':{'name':'calculator','arguments':'{"expression":"1+2"}'}}
                    ]},'finish_reason':'tool_calls'}]}]
                else:
                    answer=(f"The registered calculator returned {result['result']}."
                            if 'result' in result else
                            f"The scoped Python file contains {result['counts']['top_level_test_functions']} top-level tests.")
                    lines=[
                        {'choices':[{'index':0,'delta':{'content':answer[:len(answer)//2]},'finish_reason':None}]},
                        {'choices':[{'index':0,'delta':{'content':answer[len(answer)//2:]},
                            'finish_reason':('length' if state.mode=='final_wrong_finish' else 'stop')}]},
                        {'choices':[],'usage':{'prompt_tokens':state.n_tokens,'completion_tokens':17}},
                    ]
                self.send_response(200)
                self.send_header('Content-Type','text/event-stream; charset=utf-8')
                self.send_header('Connection','close');self.end_headers()
                try:
                    for item in lines:
                        self.wfile.write(('data: '+json.dumps(item)+'\n\n').encode())
                        self.wfile.flush()
                        if state.mode=='slow_cancel_final_stream':
                            time.sleep(.25)
                    if state.mode!='final_no_done':
                        self.wfile.write(b'data: [DONE]\n\n')
                    self.wfile.flush()
                except (OSError,BrokenPipeError):
                    pass  # A canceled client may have closed its own socket.
                self.close_connection=True
                return
            assert data['tool_choice']=='required'
            assert len(data['messages'])==2
            assert data['messages'][0]['role']=='system'
            assert data['messages'][1]['role']=='user'
            assert len(data['tools'])==1
            assert data['cache_prompt'] is False
            assert data['model']==state.model_alias
            if state.mode=='redirect':
                self.send_response(302)
                self.send_header('Location','https://outside-model.invalid/forbidden')
                self.send_header('Content-Length','0')
                self.send_header('Connection','close')
                self.end_headers()
                self.close_connection=True
                return
            if state.mode=='stream_error':
                lines=[{'error':'provider lost output while generating original native call'}]
            elif state.mode=='plain_text':
                lines=[{'choices':[{'index':0,'delta':{'content':'I will pretend I executed a tool.'},
                    'finish_reason':'stop'}]}]
            elif state.mode=='invalid_id':
                lines=[{'choices':[{'index':0,'delta':{'tool_calls':[
                    {'index':0,'id':'invalid id spaces','type':'function',
                     'function':{'name':'calculator','arguments':'{"expression":"17+25"}'}}
                ]},'finish_reason':None}]}]
            else:
                tool='python_source_structure' if state.mode in ('python_source_structure','out_of_scope') else (
                    'read_file' if state.mode=='unadvertised' else 'calculator')
                args=({'path':state.source_path} if tool=='python_source_structure'
                      else {'expression':state.expression})
                args_json=json.dumps(args,separators=(',',':'))
                halfway=len(args_json)//2
                lines=[
                    {'choices':[{'index':0,'delta':{'tool_calls':[
                        {'index':0,'id':'call_actual_local_http_native_provider_987',
                         'type':'function','function':{'name':tool,'arguments':args_json[:halfway]}}
                    ]},'finish_reason':None}]},
                    {'choices':[{'index':0,'delta':{'tool_calls':[
                        {'index':0,'function':{'arguments':args_json[halfway:]}}
                    ]},'finish_reason':None}]},
                    {'choices':[{'index':0,'delta':{},
                        'finish_reason':('stop' if state.mode=='wrong_finish' else 'tool_calls')}]},
                    {'choices':[],'usage':{'prompt_tokens':state.n_tokens,'completion_tokens':12}},
                ]
            self.send_response(200)
            self.send_header('Content-Type','text/event-stream; charset=utf-8')
            self.send_header('Connection','close')
            self.end_headers()
            try:
                for item in lines:
                    self.wfile.write(('data: '+json.dumps(item)+'\n\n').encode())
                    self.wfile.flush()
                    if state.mode=='slow_cancel_during_stream':
                        time.sleep(.25)
                if state.mode!='missing_done':
                    self.wfile.write(b'data: [DONE]\n\n')
                self.wfile.flush()
            except (OSError,BrokenPipeError):
                pass
            self.close_connection=True
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    server.daemon_threads=True
    thread=threading.Thread(target=server.serve_forever,kwargs={'poll_interval':.01},daemon=True)
    thread.start()
    try:yield f'http://127.0.0.1:{server.server_port}',state
    finally:
        server.shutdown();server.server_close();thread.join(timeout=2)


def _runtime(make_config,tmp_path,base,*,tool='calculator',stateful=False,roots=None):
    c=make_config(
        sessions__root=tmp_path/'original_private_session',
        model__base_url=base+'/v1',
        model__completion_endpoint='/chat/completions',
        model__profile_name=SourceState.model_alias,
        model__provider_name='llama.cpp',
        model__cache_enabled=False,model__max_retries=0,
        model__context_limit=4096,
        model__timeout_seconds=3,
        model__connect_timeout_seconds=2,
        model__fail_safe_timeout_seconds=3,
        model__max_generation_wall_seconds=4.0,
        model__llama_cpp_idle_slot_wait_seconds=0,
        tools__enabled=[tool],
        tools__read_roots=roots or [tmp_path],
        tools__allow_stateful_tools=stateful,
        tools__allow_side_effect_tools=False,
    )
    runtime=AgentRuntime(c)
    assert type(runtime.client) is LlamaCppClient
    return runtime


def _all_history(runtime,session):
    records=runtime.history.read_history(session)
    prior=None
    for row in records:
        verify_event_integrity(row,prior);prior=row.hash
    return records


def test_real_local_http_native_call_original_id_one_registered_calculator_and_no_duplicate_requests(make_config,tmp_path):
    with local_native_provider() as (base,server):
        runtime=_runtime(make_config,tmp_path,base)
        session=runtime.create_or_load_session()
        result=execute_native_readonly_loopback_once(runtime,
            session_id=session.session_id,user_request='Call calculator on 17+25 exactly once.',
            function_name='calculator',native_execution_opt_in=True,
            cancel_check=lambda:False,max_output_tokens=128)
        assert server.http_completions==1
        assert len(server.requested)==1
        assert len(server.requested[0]['tools'])==1
        assert server.requested[0]['tools'][0]['function']['name']=='calculator'
        assert all(x in server.metadata for x in ('props','template','tokenize','completion'))
        assert len(result.messages)==2
        assert result.messages[0]['role']=='assistant'
        assert result.messages[0]['tool_calls'][0]['id']=='call_actual_local_http_native_provider_987'
        assert result.messages[1]['role']=='tool'
        assert result.messages[1]['tool_call_id']=='call_actual_local_http_native_provider_987'
        assert json.loads(result.messages[1]['content'])=={'expression':'17+25','result':42}
        originals=_all_history(runtime,session.session_id)
        request=[e for e in originals if e.event_type=='model_request_sent']
        response=[e for e in originals if e.event_type=='model_response_received']
        tools=[e for e in originals if e.event_type=='tool_called']
        receipts=[e for e in originals if e.event_type=='tool_result']
        assert len(request)==len(response)==len(tools)==len(receipts)==1
        assert request[0].payload['budget_report']['exact_native_input_tokens']==90
        assert request[0].payload['budget_report']['required_tokens']<=4096
        assert response[0].payload['native_provider_request_event_hash']==request[0].hash
        assert response[0].payload['native_tool_action_accepted'] is True
        assert response[0].payload['completion']['original_native_transport_seconds']>=0
        assert response[0].payload['completion']['native_model_prompt_tokens_reported']==server.n_tokens
        assert response[0].payload['completion']['native_model_output_tokens_reported']==12
        assert response[0].payload['completion']['native_model_prompt_tokens_source']=='usage.prompt_tokens'
        assert response[0].payload['completion']['native_model_output_tokens_source']=='usage.completion_tokens'
        assert response[0].payload['completion']['native_model_first_fragment_seconds']>=0
        assert len(response[0].payload['provider_native_tool_fragments'])==2
        assert tools[0].payload['provider_response_event_hash']==response[0].hash
        assert receipts[0].payload['provider_tool_called_event_hash']==tools[0].hash
        assert result.source_references[0]['source_tool_result_hash']==receipts[0].hash
        assert not [e for e in originals if e.event_type=='model_retry_scheduled']
        again=AgentRuntime(runtime.config)
        assert [(e.sequence,e.hash) for e in originals]==[(e.sequence,e.hash) for e in _all_history(again,session.session_id)]
        with pytest.raises(NativeToolCallProtocolError,match='already|never replay'):
            execute_native_readonly_loopback_once(again,
                session_id=session.session_id,user_request='Do it again, no original replay.',
                function_name='calculator',native_execution_opt_in=True,
                cancel_check=lambda:False,max_output_tokens=128)
        assert server.http_completions==1


def test_actual_local_sse_native_source_reader_read_only_and_original_file_evidence(make_config,tmp_path):
    source=tmp_path/'allowed_source.py'
    source.write_text('def test_alpha(): return 1\ndef test_beta(): return 2\n')
    before=source.read_bytes()
    with local_native_provider() as (base,server):
        server.mode='python_source_structure'
        server.source_path=str(source)
        runtime=_runtime(make_config,tmp_path,base,tool='python_source_structure',stateful=True,roots=[tmp_path])
        session=runtime.create_or_load_session()
        transcript=execute_native_readonly_loopback_once(runtime,
            session_id=session.session_id,
            user_request='Inspect this permitted Python source without executing: '+str(source),
            function_name='python_source_structure',cancel_check=lambda:False,
            native_execution_opt_in=True)
        assert server.http_completions==1
        output=json.loads(transcript.messages[1]['content'])
        assert output['counts']['top_level_test_functions']==2
        assert output['source_sha256']==hashlib.sha256(before).hexdigest()
        assert source.read_bytes()==before
        events=_all_history(runtime,session.session_id)
        kinds=[e.event_type for e in events]
        assert kinds.count('file_read_requested')==kinds.count('filesystem_read')==1
        assert kinds.count('tool_called')==kinds.count('tool_result')==1
        assert kinds.index('tool_called')<kinds.index('file_read_requested')<kinds.index('filesystem_read')<kinds.index('tool_result')


@pytest.mark.parametrize('mode', [
    'unadvertised','invalid_id','stream_error','plain_text',
    'wrong_finish','missing_done','redirect',
])
def test_real_local_native_http_bad_call_never_executes_tool_or_retries_model(make_config,tmp_path,mode):
    with local_native_provider() as (base,server):
        server.mode=mode
        runtime=_runtime(make_config,tmp_path,base)
        session=runtime.create_or_load_session()
        with pytest.raises(Exception):
            execute_native_readonly_loopback_once(runtime,
                session_id=session.session_id,user_request='Call only the offered calculator.',
                function_name='calculator',native_execution_opt_in=True,
                cancel_check=lambda:False)
        assert server.http_completions==1
        events=_all_history(runtime,session.session_id)
        assert sum(e.event_type=='model_request_sent' for e in events)==1
        assert sum(e.event_type=='model_call_failed' for e in events)==1
        assert not [e for e in events if e.event_type in ('tool_called','tool_result','model_retry_scheduled')]
        original_failure=[e for e in events if e.event_type=='model_call_failed'][0].payload
        assert original_failure['automatic_retry_suppressed'] is True
        assert original_failure['provider_effect_uncertain'] is True
        assert original_failure['model_http_request_sent'] is True
        assert isinstance(original_failure['provider_native_tool_fragments'],list)
        if mode=='unadvertised':
            assert len(original_failure['provider_native_tool_fragments'])>=1
            assert original_failure['provider_native_tool_fragments'][0]['id']=='call_actual_local_http_native_provider_987'
        with pytest.raises(NativeToolCallProtocolError,match='never replay'):
            execute_native_readonly_loopback_once(runtime,
                session_id=session.session_id,user_request='Try previous native call again.',
                function_name='calculator',native_execution_opt_in=True,
                cancel_check=lambda:False)
        assert server.http_completions==1


def test_scoped_source_file_outside_read_roots_fails_without_faking_result(make_config,tmp_path):
    scoped=tmp_path/'root';scoped.mkdir()
    outside=tmp_path/'outside.py';outside.write_text('def test_sensitive(): pass\n')
    with local_native_provider() as (base,server):
        server.mode='python_source_structure';server.source_path=str(outside)
        runtime=_runtime(make_config,tmp_path,base,tool='python_source_structure',stateful=True,roots=[scoped])
        session=runtime.create_or_load_session()
        with pytest.raises(NativeToolCallProtocolError,match='execution failed'):
            execute_native_readonly_loopback_once(runtime,
                session_id=session.session_id,user_request='Inspect only permitted root.',
                function_name='python_source_structure',cancel_check=lambda:False,
                native_execution_opt_in=True)
        assert server.http_completions==1
        kinds=[e.event_type for e in _all_history(runtime,session.session_id)]
        assert kinds.count('tool_called')==kinds.count('tool_error')==1
        assert 'filesystem_read' not in kinds and 'tool_result' not in kinds


def test_exact_token_budget_failure_before_any_model_http_send(make_config,tmp_path):
    with local_native_provider() as (base,server):
        server.n_ctx=1024;server.n_tokens=1000
        runtime=_runtime(make_config,tmp_path,base)
        session=runtime.create_or_load_session()
        with pytest.raises(NativeToolCallProtocolError,match='context cannot fit'):
            execute_native_readonly_loopback_once(runtime,
                session_id=session.session_id,user_request='Must fail before original send',
                function_name='calculator',native_execution_opt_in=True,
                cancel_check=lambda:False)
        assert server.http_completions==0
        events=_all_history(runtime,session.session_id)
        assert not any(e.event_type=='model_request_sent' for e in events)
        assert 'tokenize' in server.metadata


def test_loopback_source_token_budget_disallows_proxy_environment(monkeypatch,make_config,tmp_path):
    # A compromised proxy variable cannot carry the source-only metadata or
    # model POST to a different host. This verifies the actual transport
    # instead of trusting default requests NO_PROXY environment behavior.
    monkeypatch.setenv('HTTP_PROXY','http://127.0.0.1:1')
    monkeypatch.setenv('HTTPS_PROXY','http://127.0.0.1:1')
    monkeypatch.setenv('ALL_PROXY','http://127.0.0.1:1')
    monkeypatch.setenv('NO_PROXY','')
    with local_native_provider() as (base,server):
        runtime=_runtime(make_config,tmp_path,base)
        session=runtime.create_or_load_session()
        result=execute_native_readonly_loopback_once(runtime,
            session_id=session.session_id,user_request='Native only local HTTP tool call.',
            function_name='calculator',native_execution_opt_in=True,
            cancel_check=lambda:False)
        assert server.http_completions==1
        assert json.loads(result.messages[1]['content'])['result']==42


@pytest.mark.parametrize('mode',['token_ids_only','token_ids_and_matching_count'])
def test_real_llama_cpp_token_id_array_is_counted_exactly_before_native_http_model_send(make_config,tmp_path,mode):
    with local_native_provider() as (base,server):
        server.mode=mode
        runtime=_runtime(make_config,tmp_path,base)
        session=runtime.create_or_load_session()
        result=execute_native_readonly_loopback_once(runtime,
            session_id=session.session_id,user_request='Actual llama.cpp token IDs can be counted exactly.',
            function_name='calculator',native_execution_opt_in=True,
            cancel_check=lambda:False)
        assert server.http_completions==1
        originals=_all_history(runtime,session.session_id)
        requests=[e for e in originals if e.event_type=='model_request_sent']
        assert len(requests)==1
        assert requests[0].payload['budget_report']['exact_native_input_tokens']==server.n_tokens
        assert json.loads(result.messages[1]['content'])['result']==42


@pytest.mark.parametrize('mode',[
    'token_ids_and_conflicting_count','token_ids_invalid','token_ids_empty',
])
def test_invalid_or_conflicting_llama_cpp_token_id_array_fails_closed_before_inference(make_config,tmp_path,mode):
    with local_native_provider() as (base,server):
        server.mode=mode
        runtime=_runtime(make_config,tmp_path,base)
        session=runtime.create_or_load_session()
        with pytest.raises(NativeToolCallProtocolError,match='token'):
            execute_native_readonly_loopback_once(runtime,
                session_id=session.session_id,user_request='Token IDs cannot authorize an uncertain budget.',
                function_name='calculator',native_execution_opt_in=True,
                cancel_check=lambda:False)
        assert server.http_completions==0
        assert not any(e.event_type in ('model_request_sent','tool_called','tool_result')
                       for e in _all_history(runtime,session.session_id))


@pytest.mark.parametrize('mode',[
    'template_changes','token_count_invalid','tokenizer_redirect',
    'wrong_model_alias','oversized_template',
])
def test_unverified_model_template_tokens_identity_or_redirect_blocks_inference_without_tool_side_effect(make_config,tmp_path,mode):
    with local_native_provider() as (base,server):
        server.mode=mode
        if mode=='wrong_model_alias':server.model_alias='different_backend_model_not_authorized'
        runtime=_runtime(make_config,tmp_path,base)
        session=runtime.create_or_load_session()
        with pytest.raises(NativeToolCallProtocolError):
            execute_native_readonly_loopback_once(runtime,
                session_id=session.session_id,user_request='Inspect original model metadata before any request',
                function_name='calculator',native_execution_opt_in=True,
                cancel_check=lambda:False)
        assert server.http_completions==0
        events=_all_history(runtime,session.session_id)
        assert not any(e.event_type in ('model_request_sent','tool_called','tool_result') for e in events)


def test_cancellation_after_original_native_response_never_executes_or_retries_a_tool(make_config,tmp_path):
    with local_native_provider() as (base,server):
        runtime=_runtime(make_config,tmp_path,base)
        session=runtime.create_or_load_session()
        cancel=lambda:server.http_completions>0
        with pytest.raises(NativeToolCallProtocolError,match='canceled'):
            execute_native_readonly_loopback_once(runtime,
                session_id=session.session_id,user_request='Original can be canceled after provider request.',
                function_name='calculator',native_execution_opt_in=True,
                cancel_check=cancel)
        assert server.http_completions==1
        events=_all_history(runtime,session.session_id)
        assert sum(e.event_type=='model_request_sent' for e in events)==1
        assert not [e for e in events if e.event_type in ('tool_called','tool_result')]
        assert not any(e.event_type=='model_retry_scheduled' for e in events)
        with pytest.raises(NativeToolCallProtocolError,match='never replay'):
            execute_native_readonly_loopback_once(runtime,
                session_id=session.session_id,user_request='Do not resume earlier uncertain request',
                function_name='calculator',native_execution_opt_in=True,
                cancel_check=lambda:False)
        assert server.http_completions==1


def test_no_nonloopback_endpoint_or_unknown_cancellation_can_trigger_http(make_config,tmp_path):
    with local_native_provider() as (base,server):
        runtime=_runtime(make_config,tmp_path,base)
        runtime.config.model.base_url='http://192.0.2.50:9999/v1'
        session=runtime.create_or_load_session()
        with pytest.raises(NativeToolCallProtocolError,match='broker-admitted adapter'):
            execute_native_readonly_loopback_once(runtime,
                session_id=session.session_id,user_request='No nonloopback permission.',
                function_name='calculator',native_execution_opt_in=True,
                cancel_check=lambda:False)
        runtime.config.model.base_url=base+'/v1'
        with pytest.raises(NativeToolCallProtocolError,match='canceled|unknown'):
            execute_native_readonly_loopback_once(runtime,
                session_id=session.session_id,user_request='Cannot run cancelled model.',
                function_name='calculator',native_execution_opt_in=True,
                cancel_check=lambda:True)
        assert server.http_completions==0


def test_another_process_holding_original_session_lock_blocks_model_http_and_tool_effect(make_config,tmp_path):
    import subprocess,sys
    with local_native_provider() as (base,server):
        runtime=_runtime(make_config,tmp_path,base)
        session=runtime.create_or_load_session()
        lock_path=runtime.history.active_run_path(session.session_id).with_name('execution.lock')
        helper=(
            'import fcntl,pathlib,sys,time\n'
            'p=pathlib.Path(sys.argv[1]);p.parent.mkdir(parents=True,exist_ok=True)\n'
            'with p.open("a") as f:\n'
            ' fcntl.flock(f,fcntl.LOCK_EX)\n'
            ' print("ORIGINAL_LOCK_HELD",flush=True)\n'
            ' time.sleep(1.3)\n'
        )
        worker=subprocess.Popen([sys.executable,'-c',helper,str(lock_path)],
            stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        try:
            assert worker.stdout.readline().strip()=='ORIGINAL_LOCK_HELD'
            with pytest.raises(NativeToolCallProtocolError,match='already owned'):
                execute_native_readonly_loopback_once(runtime,
                    session_id=session.session_id,
                    user_request='Do not interrupt the other process or send the model request.',
                    function_name='calculator',native_execution_opt_in=True,
                    cancel_check=lambda:False)
            assert server.http_completions==0
            assert not any(e.event_type=='model_request_sent' for e in _all_history(runtime,session.session_id))
        finally:
            worker.wait(timeout=5)
            assert worker.returncode==0
            worker.stdout.close();worker.stderr.close()
        result=execute_native_readonly_loopback_once(runtime,
            session_id=session.session_id,user_request='Original worker ended; admit one fresh request.',
            function_name='calculator',native_execution_opt_in=True,
            cancel_check=lambda:False)
        assert server.http_completions==1
        assert json.loads(result.messages[1]['content'])['result']==42
        with pytest.raises(NativeToolCallProtocolError,match='never replay'):
            execute_native_readonly_loopback_once(runtime,
                session_id=session.session_id,user_request='Never send again',
                function_name='calculator',native_execution_opt_in=True,
                cancel_check=lambda:False)
        assert server.http_completions==1


def test_only_readonly_registered_tools_and_explicit_opt_in_are_supported(make_config,tmp_path):
    with local_native_provider() as (base,server):
        runtime=_runtime(make_config,tmp_path,base)
        session=runtime.create_or_load_session()
        with pytest.raises(NativeToolCallProtocolError,match='only|Only|read-only'):
            execute_native_readonly_loopback_once(runtime,
                session_id=session.session_id,user_request='Execute shell unexpectedly',
                function_name='shell',native_execution_opt_in=True,
                cancel_check=lambda:False)
        with pytest.raises(NativeToolCallProtocolError,match='Explicit'):
            execute_native_readonly_loopback_once(runtime,
                session_id=session.session_id,user_request='Never without opt in',
                function_name='calculator',native_execution_opt_in=False,
                cancel_check=lambda:False)
        assert server.http_completions==0
