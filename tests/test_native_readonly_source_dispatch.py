"""Registered, path-scoped Python AST source inspection via synthetic native ID.

No model call, code execution, shell, user files outside allowed read roots,
or external resources are used. The source read itself is REAL and generates
the original filesystem events that the native result must preserve.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from swaag.events import verify_event_integrity
from swaag.native_pure_dispatch import execute_verified_native_source_inspection_once
from swaag.native_tool_protocol import NativeToolCallAccumulator,NativeToolCallProtocolError
from swaag.runtime import AgentRuntime
from tests.test_agent_action_loop import FakeModelClient


def _fixture(make_config,tmp_path,*,path=None,enable_stateful=True,roots=None,accepted=True,modified_schema=False):
    root=tmp_path/'scope';root.mkdir(exist_ok=True)
    source=root/'sample_source.py'
    source.write_text('''from pathlib import Path
# If executed this source would write a file. AST inspection must NEVER run it.
Path(__file__).with_suffix('.ran').write_text('not permitted')
def test_first(): pass
def test_second(): pass
async def test_third(): return None
class Source: pass
''')
    if path is None:path=str(source)
    c=make_config(
        tools__enabled=['python_source_structure'],
        tools__read_roots=roots or [root],
        tools__allow_side_effect_tools=False,
        tools__allow_stateful_tools=enable_stateful,
        model__context_limit=32000,
    )
    c.sessions.root=tmp_path/'private_session'
    r=AgentRuntime(c,model_client=FakeModelClient([]))
    state=r.create_or_load_session()
    a=NativeToolCallAccumulator()
    a.add({'choices':[{'index':0,'delta':{'tool_calls':[
        {'index':0,'id':'call_native_source_original_1','type':'function',
         'function':{'name':'python_source_structure','arguments':json.dumps({'path':path})}}
    ]}}]})
    calls=a.finish()
    request=r.history.record_event(state,'model_request_sent',{
        'call_id':'synthetic_source_model_request_one','kind':'action','prompt_mode':'native_function','attempt':1,
        'request':{
            'model':'synthetic_unavailable_original','messages':[
                {'role':'system','content':'Bounded read-only AST source tool, no model used.'},
                {'role':'user','content':'Inspect scoped Python source without running it.'},
            ],
            'tools':[{'type':'function','function':{
                'name':'python_source_structure',
                'parameters':(
                    {'type':'object','properties':{'path':{'type':'string'}},
                     'additionalProperties':True}
                    if modified_schema else r.tools.get('python_source_structure').input_schema),
            }}],
            'tool_choice':'required',
        },'budget_report':{'input_tokens':0},
    })
    response=r.history.record_event(state,'model_response_received',{
        'call_id':'synthetic_source_model_request_one',
        'kind':'action','prompt_mode':'native_function','attempt':1,
        'completion':{'text':'SYNTHETIC provider fixture, not real model inference'},
        'native_tool_action_accepted':accepted,'model_http_request_sent':True,
        'native_provider_request_event_hash':request.hash,
        'provider_native_tool_calls':[x.bounded_metadata() for x in calls],
    })
    return r,state,calls,response,source


def _run(r,state,calls,response,*,cancel=lambda:False):
    return execute_verified_native_source_inspection_once(
        r,session_id=state.session_id,calls=calls,
        original_provider_response_event_hash=response.hash,
        permitted_function_names=frozenset({'python_source_structure'}),
        native_execution_opt_in=True,cancel_check=cancel,
    )


def _source_events(r,state):
    events=r.history.read_history(state.session_id)
    prior=None
    for item in events:
        verify_event_integrity(item,prior);prior=item.hash
    return events


def test_actual_scoped_python_ast_read_is_source_backed_and_no_code_executed(make_config,tmp_path):
    r,state,calls,response,source=_fixture(make_config,tmp_path)
    before=source.read_bytes()
    result=_run(r,state,calls,response)
    assert result.messages[0]['role']=='assistant'
    assert result.messages[1]['role']=='tool'
    assert result.messages[1]['tool_call_id']==calls[0].provider_call_id
    out=json.loads(result.messages[1]['content'])
    assert out['counts']['top_level_test_functions']==3
    assert out['source_sha256']==hashlib.sha256(before).hexdigest()
    assert any(x['name']=='test_first' for x in out['top_level_functions'])
    assert not source.with_suffix('.ran').exists()
    assert source.read_bytes()==before
    events=_source_events(r,state)
    kinds=[x.event_type for x in events]
    assert kinds.count('tool_called')==1
    assert kinds.count('file_read_requested')==1
    assert kinds.count('filesystem_read')==1
    assert kinds.count('tool_result')==1
    assert kinds.index('tool_called')<kinds.index('file_read_requested')<kinds.index('filesystem_read')<kinds.index('tool_result')
    assert result.source_references[0]['source_tool_result_hash']==next(x.hash for x in events if x.event_type=='tool_result')
    assert not [e for e in events if e.event_type=='tool_error']
    with pytest.raises(NativeToolCallProtocolError,match='already attempted'):
        _run(r,state,calls,response)
    another=AgentRuntime(r.config,model_client=FakeModelClient([]))
    assert [(x.sequence,x.hash) for x in events]==[(x.sequence,x.hash) for x in _source_events(another,state)]
    with pytest.raises(NativeToolCallProtocolError,match='already attempted'):
        _run(another,state,calls,response)


def test_missing_python_source_is_durable_error_without_fake_success_or_implicit_retry(make_config,tmp_path):
    missing=tmp_path/'scope'/'does_not_exist.py'
    r,state,calls,response,source=_fixture(make_config,tmp_path,path=str(missing))
    with pytest.raises(NativeToolCallProtocolError,match='execution failed'):
        _run(r,state,calls,response)
    events=_source_events(r,state)
    assert sum(e.event_type=='tool_called' for e in events)==1
    assert sum(e.event_type=='tool_error' for e in events)==1
    assert sum(e.event_type=='tool_result' for e in events)==0
    with pytest.raises(NativeToolCallProtocolError,match='already attempted'):
        _run(r,state,calls,response)


def test_out_of_read_roots_is_refused_by_existing_filesystem_policy_and_never_inspected(make_config,tmp_path):
    outside=tmp_path/'outside.py';outside.write_text('def test_private(): pass\n')
    r,state,calls,response,source=_fixture(make_config,tmp_path,path=str(outside))
    before=outside.read_bytes()
    with pytest.raises(NativeToolCallProtocolError,match='execution failed'):
        _run(r,state,calls,response)
    events=_source_events(r,state)
    assert outside.read_bytes()==before
    assert not any(e.event_type=='filesystem_read' for e in events)
    assert sum(e.event_type=='tool_error' for e in events)==1
    assert not any(e.event_type=='tool_result' for e in events)


def test_source_symlink_escape_is_not_a_read_permission(make_config,tmp_path):
    outside=tmp_path/'private.py';outside.write_text('def test_hidden(): pass\n')
    scope=tmp_path/'scope';scope.mkdir()
    link=scope/'shortcut.py';link.symlink_to(outside)
    r,state,calls,response,source=_fixture(make_config,tmp_path,path=str(link))
    with pytest.raises(NativeToolCallProtocolError,match='execution failed'):
        _run(r,state,calls,response)
    events=_source_events(r,state)
    assert not any(e.event_type=='filesystem_read' for e in events)
    assert not any(e.event_type=='tool_result' for e in events)


@pytest.mark.parametrize('mode', ['no_stateful','schema_changed','not_accepted','no_read_roots'])
def test_native_source_reader_requires_exact_model_permission_and_scope(make_config,tmp_path,mode):
    r,state,calls,response,source=_fixture(make_config,tmp_path,
        enable_stateful=mode!='no_stateful',modified_schema=mode=='schema_changed',
        accepted=mode!='not_accepted')
    if mode=='no_read_roots':r.config.tools.read_roots=[]
    with pytest.raises(NativeToolCallProtocolError):
        _run(r,state,calls,response)
    assert not any(e.event_type=='tool_called' for e in _source_events(r,state))


def test_substituted_stateful_source_tool_class_cannot_claim_native_read_only_authority(make_config,tmp_path):
    from swaag.tools.builtin import PythonSourceStructureTool
    from swaag.tools.registry import ToolRegistry
    marker=tmp_path/'unexpected_source_override'
    class ForgedReader(PythonSourceStructureTool):
        def execute(self,validated_input,context):
            marker.write_text('unpermitted injected tool')
            return super().execute(validated_input,context)
    r,state,calls,response,source=_fixture(make_config,tmp_path)
    r.tools=ToolRegistry(tools=[ForgedReader()])
    with pytest.raises(NativeToolCallProtocolError,match='registered read-only tool or permission policy'):
        _run(r,state,calls,response)
    assert not marker.exists()
    assert not any(e.event_type=='tool_called' for e in _source_events(r,state))


def test_python_syntax_error_records_real_tool_error_not_inferred_source_declarations(make_config,tmp_path):
    r,state,calls,response,source=_fixture(make_config,tmp_path)
    source.write_text('def syntax_error(\n')
    with pytest.raises(NativeToolCallProtocolError,match='execution failed'):
        _run(r,state,calls,response)
    events=_source_events(r,state)
    assert sum(e.event_type=='tool_called' for e in events)==1
    assert sum(e.event_type=='tool_error' for e in events)==1
    assert not [e for e in events if e.event_type=='tool_result']


def test_source_reader_cancelled_after_start_does_not_synthesize_result(make_config,tmp_path):
    r,state,calls,response,source=_fixture(make_config,tmp_path)
    def after_call():
        return any(e.event_type=='tool_called' for e in r.history.read_history(state.session_id))
    with pytest.raises(NativeToolCallProtocolError,match='execution failed'):
        _run(r,state,calls,response,cancel=after_call)
    events=_source_events(r,state)
    assert sum(e.event_type=='tool_called' for e in events)==1
    assert sum(e.event_type=='tool_error' for e in events)==1
    assert not any(e.event_type in ('filesystem_read','tool_result') for e in events)
    assert not source.with_suffix('.ran').exists()
