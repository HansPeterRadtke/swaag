"""Real local SSE/native assistant-tool-assistant completion and no replay.

Two HTTP model-format POSTs go only to a synthetic loopback server. The real
registered read-only calculator/AST tool runs exactly once between them.
Neither the shared Qwen service nor a provider account is contacted.
"""
from __future__ import annotations

import hashlib
import json

import pytest

from swaag.model import ModelStreamProtocolError, ModelNativeToolResponseUnsupported
from swaag.native_loopback_agent import (
    execute_native_readonly_loopback_round_trip_once,
    NativeReadOnlyRoundTrip,
)
from swaag.native_tool_protocol import NativeToolCallProtocolError
from swaag.runtime import AgentRuntime
from tests.test_native_loopback_agent import local_native_provider, _runtime, _all_history


def _run(runtime, session_id, *, function_name='calculator', cancel_check=lambda:False):
    return execute_native_readonly_loopback_round_trip_once(
        runtime,
        session_id=session_id,
        user_request='Use the advertised registered tool once and return the verified source result.',
        function_name=function_name,
        cancel_check=cancel_check,
        native_execution_opt_in=True,
        max_native_tool_tokens=128,
        max_final_answer_tokens=128,
    )


def test_full_native_assistant_tool_final_answer_uses_real_HTTP_registered_calculator_and_replay_is_read_only(make_config,tmp_path):
    with local_native_provider() as (base,server):
        runtime=_runtime(make_config,tmp_path,base)
        session=runtime.create_or_load_session()
        result=_run(runtime,session.session_id)
        assert isinstance(result,NativeReadOnlyRoundTrip)
        assert result.final_assistant_text=='The registered calculator returned 42.'
        assert result.final_model_prompt_tokens==server.n_tokens
        assert result.final_model_completion_tokens==17
        assert result.final_model_wall_seconds>=0
        assert server.http_completions==2
        assert len(server.requested)==2
        first,final=server.requested
        assert len(first['tools'])==1 and first['tool_choice']=='required'
        assert 'tools' not in final and 'tool_choice' not in final
        assert [m['role'] for m in final['messages']]==['system','user','assistant','tool']
        assert final['messages'][:2]==first['messages']
        assert final['messages'][2]['tool_calls'][0]['id']=='call_actual_local_http_native_provider_987'
        assert final['messages'][3]['tool_call_id']=='call_actual_local_http_native_provider_987'
        assert json.loads(final['messages'][3]['content'])=={'expression':'17+25','result':42}
        assert len(result.tool_conversation.messages)==2
        original=_all_history(runtime,session.session_id)
        model_requests=[e for e in original if e.event_type=='model_request_sent']
        model_responses=[e for e in original if e.event_type=='model_response_received']
        tool_called=[e for e in original if e.event_type=='tool_called']
        tool_results=[e for e in original if e.event_type=='tool_result']
        assert len(model_requests)==len(model_responses)==2
        assert len(tool_called)==len(tool_results)==1
        assert model_requests[-1].payload['request']['messages']==final['messages']
        assert model_requests[-1].payload['native_original_result_event_hash']==tool_results[0].hash
        assert model_responses[-1].payload['native_final_request_event_hash']==model_requests[-1].hash
        assert model_responses[-1].payload['native_original_result_event_hash']==tool_results[0].hash
        assert model_responses[-1].payload['completion']['text']==result.final_assistant_text
        projected=[e.payload['message'] for e in original if e.event_type=='message_added']
        assert len(projected)==2
        assert projected[0]['role']=='user'
        assert projected[0]['content']=='Use the advertised registered tool once and return the verified source result.'
        assert projected[1]['role']=='assistant'
        assert projected[1]['content']==result.final_assistant_text
        assert projected[1]['metadata']['source_model_response_event_hash']==model_responses[-1].hash
        assert projected[1]['metadata']['source_tool_result_event_hash']==tool_results[0].hash
        assert projected[1]['metadata']['source_generated_authority']=='untrusted_model_output'
        assert [m.role for m in AgentRuntime(runtime.config).create_or_load_session(session.session_id).messages]==['user','assistant']
        assert model_requests[-1].payload['budget_report']['exact_native_input_tokens']==server.n_tokens
        assert model_requests[-1].payload['budget_report']['required_tokens']<=runtime.config.model.context_limit
        assert result.final_request_event_hash==model_requests[-1].hash
        assert result.final_response_event_hash==model_responses[-1].hash
        assert [e.event_type for e in original if e.event_type in ('turn_started','turn_finished')]==['turn_started','turn_finished']
        assert original[-1].payload['assistant_text']==result.final_assistant_text
        assert original[-1].payload['tool_steps']==1
        assert not any(e.event_type in ('tool_error','model_call_failed','retry','model_retry_scheduled') for e in original)
        fresh=AgentRuntime(runtime.config)
        assert [(e.sequence,e.hash) for e in original]==[(e.sequence,e.hash) for e in _all_history(fresh,session.session_id)]
        with pytest.raises(NativeToolCallProtocolError,match='never replay'):
            _run(fresh,session.session_id)
        assert server.http_completions==2


def test_real_llama_cpp_token_id_array_authorizes_both_exact_native_context_budgets(make_config,tmp_path):
    # The actual resident backend reports `tokens`, not `n_tokens`, on
    # BOTH the initial function-call and the final assistant turn budget.
    # This stays a local synthetic SSE model for the two generation requests.
    with local_native_provider() as (base,server):
        server.mode='token_ids_only'
        runtime=_runtime(make_config,tmp_path,base)
        session=runtime.create_or_load_session()
        result=_run(runtime,session.session_id)
        assert result.final_assistant_text=='The registered calculator returned 42.'
        assert server.http_completions==2
        requests=[e for e in _all_history(runtime,session.session_id)
                  if e.event_type=='model_request_sent']
        assert len(requests)==2
        assert all(e.payload['budget_report']['exact_native_input_tokens']==server.n_tokens
                   for e in requests)
        assert requests[-1].payload['request']['messages'][-1]['role']=='tool'
        assert all(e.payload['budget_report']['model_free_source_confirmation'] is True
                   for e in requests)
        assert result.final_model_prompt_tokens==server.n_tokens


def test_full_native_scoped_AST_source_reader_final_answer_is_grounded_in_actual_file_read(make_config,tmp_path):
    source=tmp_path/'safe_read_only.py'
    source.write_text('def test_one(): pass\ndef test_two(): pass\n')
    before=source.read_bytes()
    with local_native_provider() as (base,server):
        server.mode='python_source_structure'
        server.source_path=str(source)
        runtime=_runtime(make_config,tmp_path,base,tool='python_source_structure',stateful=True)
        session=runtime.create_or_load_session()
        result=_run(runtime,session.session_id,function_name='python_source_structure')
        assert result.final_assistant_text=='The scoped Python file contains 2 top-level tests.'
        assert server.http_completions==2
        assert json.loads(result.tool_conversation.messages[1]['content'])['source_sha256']==hashlib.sha256(before).hexdigest()
        assert source.read_bytes()==before
        assert not source.with_suffix('.executed').exists()
        events=_all_history(runtime,session.session_id)
        kinds=[e.event_type for e in events]
        assert kinds.count('model_request_sent')==kinds.count('model_response_received')==2
        assert kinds.count('file_read_requested')==kinds.count('filesystem_read')==1
        assert kinds.count('tool_called')==kinds.count('tool_result')==1
        assert kinds.index('tool_result')<kinds.index('model_request_sent',kinds.index('tool_result'))
        assert kinds[-1]=='turn_finished'
        assert kinds.count('turn_started')==1 and kinds.count('turn_finished')==1
        assert kinds.count('message_added')==2
        assert AgentRuntime(runtime.config).create_or_load_session(session.session_id).turn_count==1
        assert kinds.index('model_response_received',kinds.index('tool_result'))<len(kinds)-1


@pytest.mark.parametrize('mode', [
    'final_error','final_no_done','final_wrong_finish','final_model_calls_tool',
])
def test_post_tool_final_model_failure_never_replays_the_original_model_or_tool(make_config,tmp_path,mode):
    with local_native_provider() as (base,server):
        server.mode=mode
        runtime=_runtime(make_config,tmp_path,base)
        session=runtime.create_or_load_session()
        with pytest.raises((ModelStreamProtocolError,NativeToolCallProtocolError,ModelNativeToolResponseUnsupported)):
            _run(runtime,session.session_id)
        assert server.http_completions==2
        events=_all_history(runtime,session.session_id)
        kinds=[e.event_type for e in events]
        assert kinds.count('model_request_sent')==2
        assert kinds.count('model_response_received')==1
        assert kinds.count('tool_called')==kinds.count('tool_result')==1
        assert kinds.count('model_call_failed')==1
        assert kinds.count('model_retry_scheduled')==0
        assert kinds.count('message_added')==1
        assert [e.payload['message']['role'] for e in events if e.event_type=='message_added']==['user']
        failure=next(e for e in events if e.event_type=='model_call_failed').payload
        assert failure['automatic_retry_suppressed'] is True
        assert failure['provider_effect_uncertain'] is True
        assert failure['completion_result_verified'] is False
        assert failure['source_final_model_request_event_hash']==[
            e for e in events if e.event_type=='model_request_sent'][-1].hash
        fresh=AgentRuntime(runtime.config)
        assert [(e.sequence,e.hash) for e in events]==[(e.sequence,e.hash) for e in _all_history(fresh,session.session_id)]
        with pytest.raises(NativeToolCallProtocolError,match='never replay'):
            _run(fresh,session.session_id)
        assert server.http_completions==2


def test_after_real_tool_the_second_native_prompt_fails_exact_context_budget_before_second_POST(make_config,tmp_path):
    with local_native_provider() as (base,server):
        server.mode='final_overflow'
        runtime=_runtime(make_config,tmp_path,base)
        session=runtime.create_or_load_session()
        with pytest.raises(NativeToolCallProtocolError,match='context cannot fit'):
            _run(runtime,session.session_id)
        assert server.http_completions==1
        events=_all_history(runtime,session.session_id)
        assert sum(e.event_type=='model_request_sent' for e in events)==1
        assert sum(e.event_type=='tool_result' for e in events)==1
        assert not any(e.event_type in ('model_call_failed','model_retry_scheduled') for e in events)
        fresh=AgentRuntime(runtime.config)
        with pytest.raises(NativeToolCallProtocolError,match='never replay'):
            _run(fresh,session.session_id)
        assert server.http_completions==1


def test_cancel_after_original_verified_tool_result_prevents_second_model_request(make_config,tmp_path):
    with local_native_provider() as (base,server):
        runtime=_runtime(make_config,tmp_path,base)
        session=runtime.create_or_load_session()
        def cancel_after_tool_result():
            return any(e.event_type=='tool_result' for e in runtime.history.read_history(session.session_id))
        with pytest.raises(NativeToolCallProtocolError,match='canceled'):
            _run(runtime,session.session_id,cancel_check=cancel_after_tool_result)
        assert server.http_completions==1
        events=_all_history(runtime,session.session_id)
        assert sum(e.event_type=='tool_result' for e in events)==1
        assert sum(e.event_type=='model_request_sent' for e in events)==1
        assert not any(e.event_type=='model_call_failed' for e in events)
        with pytest.raises(NativeToolCallProtocolError,match='never replay'):
            _run(runtime,session.session_id)
        assert server.http_completions==1


def test_default_off_roundtrip_cannot_send_either_model_request(make_config,tmp_path):
    with local_native_provider() as (base,server):
        runtime=_runtime(make_config,tmp_path,base)
        session=runtime.create_or_load_session()
        with pytest.raises(NativeToolCallProtocolError,match='opt-in'):
            execute_native_readonly_loopback_round_trip_once(runtime,
                session_id=session.session_id,user_request='Unapproved native action',
                function_name='calculator',cancel_check=lambda:False)
        assert server.http_completions==0
        assert not [e for e in _all_history(runtime,session.session_id) if e.event_type=='model_request_sent']


def test_exact_durable_tool_result_resumes_after_prior_pre_final_context_failure_without_reexecuting_tool(make_config,tmp_path):
    from swaag.native_loopback_agent import resume_verified_native_loopback_final_answer_once
    with local_native_provider() as (base,server):
        server.mode='final_overflow'
        runtime=_runtime(make_config,tmp_path,base)
        session=runtime.create_or_load_session()
        with pytest.raises(NativeToolCallProtocolError,match='context cannot fit'):
            _run(runtime,session.session_id)
        assert server.http_completions==1
        before=_all_history(runtime,session.session_id)
        assert sum(e.event_type=='tool_called' for e in before)==1
        assert sum(e.event_type=='tool_result' for e in before)==1
        assert sum(e.event_type=='model_request_sent' for e in before)==1
        assert not any(e.event_type=='model_call_failed' for e in before)
        original_last=before[-1].hash

        # The original prior model/tool source remains complete. A separate
        # new runtime can continue the answer-only phase after a fresh, explicit
        # opt-in; it must never request or execute the original tool again.
        server.mode='calculator'
        resumed=AgentRuntime(runtime.config)
        reply=resume_verified_native_loopback_final_answer_once(
            resumed,session_id=session.session_id,cancel_check=lambda:False,
            native_execution_opt_in=True,max_final_answer_tokens=128,
        )
        assert reply.final_assistant_text=='The registered calculator returned 42.'
        assert server.http_completions==2
        assert 'tools' not in server.requested[1]
        assert len(server.requested[1]['messages'])==4
        assert server.requested[1]['messages'][2]['tool_calls'][0]['id']==server.requested[1]['messages'][3]['tool_call_id']
        after=_all_history(resumed,session.session_id)
        assert after[len(before)-1].hash==original_last
        assert [(x.sequence,x.hash) for x in before]==[(x.sequence,x.hash) for x in after[:len(before)]]
        assert sum(e.event_type=='model_request_sent' for e in after)==2
        assert sum(e.event_type=='model_response_received' for e in after)==2
        assert sum(e.event_type=='tool_called' for e in after)==sum(e.event_type=='tool_result' for e in after)==1
        assert [e.payload['message']['role'] for e in after if e.event_type=='message_added']==['user','assistant']
        assert sum(e.event_type=='turn_finished' for e in after)==1
        restored=AgentRuntime(runtime.config).create_or_load_session(session.session_id)
        assert restored.messages[-1].content==reply.final_assistant_text and restored.turn_count==1
        with pytest.raises(NativeToolCallProtocolError,match='original accepted model tool call|no prior final POST'):
            resume_verified_native_loopback_final_answer_once(
                AgentRuntime(runtime.config),session_id=session.session_id,
                cancel_check=lambda:False,native_execution_opt_in=True,
            )
        assert server.http_completions==2


def test_cancel_after_tool_completion_can_resume_final_answer_only_with_fresh_explicit_opt_in(make_config,tmp_path):
    from swaag.native_loopback_agent import resume_verified_native_loopback_final_answer_once
    with local_native_provider() as (base,server):
        runtime=_runtime(make_config,tmp_path,base)
        session=runtime.create_or_load_session()
        def cancel_if_tool_recorded():
            return any(e.event_type=='tool_result' for e in runtime.history.read_history(session.session_id))
        with pytest.raises(NativeToolCallProtocolError,match='canceled'):
            _run(runtime,session.session_id,cancel_check=cancel_if_tool_recorded)
        assert server.http_completions==1
        with pytest.raises(NativeToolCallProtocolError,match='Fresh explicit'):
            resume_verified_native_loopback_final_answer_once(
                AgentRuntime(runtime.config),session_id=session.session_id,
                cancel_check=lambda:False,native_execution_opt_in=False,
            )
        assert server.http_completions==1
        result=resume_verified_native_loopback_final_answer_once(
            AgentRuntime(runtime.config),session_id=session.session_id,
            cancel_check=lambda:False,native_execution_opt_in=True,
        )
        assert result.final_assistant_text=='The registered calculator returned 42.'
        assert server.http_completions==2
        assert len([e for e in _all_history(runtime,session.session_id) if e.event_type=='tool_called'])==1


@pytest.mark.parametrize('mode', ['final_error','final_no_done'])
def test_after_uncertain_final_provider_request_no_resumption_or_tool_replay_allowed(make_config,tmp_path,mode):
    from swaag.native_loopback_agent import resume_verified_native_loopback_final_answer_once
    with local_native_provider() as (base,server):
        server.mode=mode
        runtime=_runtime(make_config,tmp_path,base)
        session=runtime.create_or_load_session()
        with pytest.raises(ModelStreamProtocolError):
            _run(runtime,session.session_id)
        assert server.http_completions==2
        before=_all_history(runtime,session.session_id)
        assert any(e.event_type=='model_call_failed' for e in before)
        with pytest.raises(NativeToolCallProtocolError,match='no prior final POST|original accepted model tool call'):
            resume_verified_native_loopback_final_answer_once(
                AgentRuntime(runtime.config),session_id=session.session_id,
                cancel_check=lambda:False,native_execution_opt_in=True,
            )
        assert server.http_completions==2
        assert len([e for e in _all_history(runtime,session.session_id) if e.event_type=='tool_called'])==1


def test_revoked_tool_authority_prevents_resumed_final_model_request(make_config,tmp_path):
    from swaag.native_loopback_agent import resume_verified_native_loopback_final_answer_once
    with local_native_provider() as (base,server):
        server.mode='final_overflow'
        runtime=_runtime(make_config,tmp_path,base)
        session=runtime.create_or_load_session()
        with pytest.raises(NativeToolCallProtocolError):
            _run(runtime,session.session_id)
        assert server.http_completions==1
        runtime.config.tools.enabled=[]
        server.mode='calculator'
        with pytest.raises(NativeToolCallProtocolError,match='revoked'):
            resume_verified_native_loopback_final_answer_once(
                AgentRuntime(runtime.config),session_id=session.session_id,
                cancel_check=lambda:False,native_execution_opt_in=True,
            )
        assert server.http_completions==1


def test_new_user_instruction_after_verified_tool_result_invalidates_old_native_final_resumption(make_config,tmp_path):
    from swaag.native_loopback_agent import resume_verified_native_loopback_final_answer_once
    with local_native_provider() as (base,server):
        server.mode='final_overflow'
        runtime=_runtime(make_config,tmp_path,base)
        session=runtime.create_or_load_session()
        with pytest.raises(NativeToolCallProtocolError):
            _run(runtime,session.session_id)
        assert server.http_completions==1
        updated=runtime.create_or_load_session(session.session_id)
        runtime._refresh_state_from_history(updated)
        runtime.history.record_event(updated,'message_added',{
            'message':{'role':'user','content':'Stop and change the previous request.',
                       'created_at':'2026-11-29T03:00:00+00:00',
                       'name':None,'metadata':{}},
        })
        server.mode='calculator'
        with pytest.raises(NativeToolCallProtocolError,match='latest tool result'):
            resume_verified_native_loopback_final_answer_once(
                AgentRuntime(runtime.config),session_id=session.session_id,
                cancel_check=lambda:False,native_execution_opt_in=True,
            )
        assert server.http_completions==1


def test_resume_original_AST_file_provenance_without_reading_file_twice(make_config,tmp_path):
    from swaag.native_loopback_agent import resume_verified_native_loopback_final_answer_once
    path=tmp_path/'original_source.py'
    path.write_text('def test_a(): return 1\ndef test_b(): return 2\n')
    before=path.read_bytes()
    with local_native_provider() as (base,server):
        server.mode='python_source_structure'
        server.source_path=str(path)
        runtime=_runtime(make_config,tmp_path,base,tool='python_source_structure',stateful=True)
        session=runtime.create_or_load_session()
        def cancel_once_file_read_is_recorded():
            return any(e.event_type=='tool_result' for e in runtime.history.read_history(session.session_id))
        with pytest.raises(NativeToolCallProtocolError,match='canceled'):
            _run(runtime,session.session_id,function_name='python_source_structure',
                 cancel_check=cancel_once_file_read_is_recorded)
        assert server.http_completions==1
        source_events=_all_history(runtime,session.session_id)
        assert len([e for e in source_events if e.event_type=='filesystem_read'])==1
        server.mode='python_source_structure'
        answer=resume_verified_native_loopback_final_answer_once(
            AgentRuntime(runtime.config),session_id=session.session_id,
            cancel_check=lambda:False,native_execution_opt_in=True,
        )
        assert answer.final_assistant_text=='The scoped Python file contains 2 top-level tests.'
        assert server.http_completions==2
        assert path.read_bytes()==before
        events=_all_history(runtime,session.session_id)
        assert sum(e.event_type=='filesystem_read' for e in events)==1
        assert sum(e.event_type=='tool_called' for e in events)==1
        assert sum(e.event_type=='tool_result' for e in events)==1
        assert sum(e.event_type=='model_response_received' for e in events)==2


def test_cancel_authority_failure_before_first_post_fails_closed(make_config,tmp_path):
    with local_native_provider() as (base,server):
        runtime=_runtime(make_config,tmp_path,base)
        session=runtime.create_or_load_session()
        def unavailable():raise RuntimeError('missing current control owner')
        with pytest.raises(NativeToolCallProtocolError,match='authority became unavailable'):
            _run(runtime,session.session_id,cancel_check=unavailable)
        assert server.http_completions==0
        assert not [e for e in _all_history(runtime,session.session_id) if e.event_type=='model_request_sent']


def test_cancel_authority_becomes_unknown_during_first_native_SSE_and_tool_never_executes(make_config,tmp_path):
    from swaag.preemption import ModelCallPreempted
    with local_native_provider() as (base,server):
        server.mode='slow_cancel_during_stream'
        runtime=_runtime(make_config,tmp_path,base)
        session=runtime.create_or_load_session()
        def cancellation_probe():
            if server.http_completions:
                raise RuntimeError('active control source unavailable midstream')
            return False
        with pytest.raises(ModelCallPreempted):
            _run(runtime,session.session_id,cancel_check=cancellation_probe)
        assert server.http_completions==1
        history=_all_history(runtime,session.session_id)
        assert sum(e.event_type=='model_request_sent' for e in history)==1
        assert sum(e.event_type=='model_call_failed' for e in history)==1
        assert not [e for e in history if e.event_type in ('tool_called','tool_result','model_retry_scheduled')]
        assert [e.payload for e in history if e.event_type=='model_call_failed'][0]['automatic_retry_suppressed'] is True


def test_cancel_authority_becomes_unknown_during_second_native_SSE_and_tool_does_not_repeat(make_config,tmp_path):
    from swaag.preemption import ModelCallPreempted
    with local_native_provider() as (base,server):
        server.mode='slow_cancel_final_stream'
        runtime=_runtime(make_config,tmp_path,base)
        session=runtime.create_or_load_session()
        def cancel_if_control_unknown_during_final():
            if server.http_completions>=2:
                raise RuntimeError('final response cancellation state unknown')
            return False
        with pytest.raises(ModelCallPreempted):
            _run(runtime,session.session_id,cancel_check=cancel_if_control_unknown_during_final)
        assert server.http_completions==2
        original=_all_history(runtime,session.session_id)
        assert sum(e.event_type=='tool_called' for e in original)==sum(e.event_type=='tool_result' for e in original)==1
        assert sum(e.event_type=='model_request_sent' for e in original)==2
        assert sum(e.event_type=='model_call_failed' for e in original)==1
        assert not any(e.event_type=='model_retry_scheduled' for e in original)
        with pytest.raises(NativeToolCallProtocolError,match='never replay'):
            _run(AgentRuntime(runtime.config),session.session_id)
        assert server.http_completions==2


def test_revoked_original_AST_read_roots_prevent_final_model_disclosure(make_config,tmp_path):
    from swaag.native_loopback_agent import resume_verified_native_loopback_final_answer_once
    source=tmp_path/'authorized_source.py'
    source.write_text('def test_private_source(): pass\n')
    other=tmp_path/'new_disjoint_read_root'
    other.mkdir()
    with local_native_provider() as (base,server):
        server.mode='python_source_structure'
        server.source_path=str(source)
        runtime=_runtime(make_config,tmp_path,base,tool='python_source_structure',stateful=True,roots=[tmp_path])
        session=runtime.create_or_load_session()
        def cancel_after_original_read():
            return any(e.event_type=='tool_result' for e in runtime.history.read_history(session.session_id))
        with pytest.raises(NativeToolCallProtocolError,match='canceled'):
            _run(runtime,session.session_id,function_name='python_source_structure',
                 cancel_check=cancel_after_original_read)
        assert server.http_completions==1
        assert len([e for e in _all_history(runtime,session.session_id) if e.event_type=='filesystem_read'])==1
        runtime.config.tools.read_roots=[other]
        with pytest.raises(NativeToolCallProtocolError,match='read-root scope denies|no longer latest'):
            resume_verified_native_loopback_final_answer_once(
                AgentRuntime(runtime.config),session_id=session.session_id,
                cancel_check=lambda:False,native_execution_opt_in=True,
            )
        assert server.http_completions==1
        assert source.read_text()=='def test_private_source(): pass\n'
        # Original file was read once under old permission, never delivered
        # to a new model response after the owner revoked that read root.
        assert sum(e.event_type=='model_request_sent' for e in _all_history(runtime,session.session_id))==1


def test_tampering_with_model_facing_original_tool_result_cannot_authorize_final_model_post(make_config,tmp_path):
    from swaag.native_loopback_agent import (
        _finish_verified_native_tool_result_loopback_once,
        execute_native_readonly_loopback_once,
    )
    with local_native_provider() as (base,server):
        runtime=_runtime(make_config,tmp_path,base)
        session=runtime.create_or_load_session()
        transcript=execute_native_readonly_loopback_once(runtime,
            session_id=session.session_id,
            user_request='Select calculator once for source-linked native transport.',
            function_name='calculator',native_execution_opt_in=True,
            cancel_check=lambda:False,max_output_tokens=128)
        assert server.http_completions==1
        # A caller changing only its in-memory model-facing response cannot
        # mutate the original durable provider call or tool-result receipt.
        transcript.messages[1]['content']='{"expression":"17+25","result":99999}'
        with pytest.raises(NativeToolCallProtocolError,match='differ from original source evidence'):
            _finish_verified_native_tool_result_loopback_once(runtime,
                session_id=session.session_id,tool_conversation=transcript,
                native_execution_opt_in=True,cancel_check=lambda:False,
                max_final_answer_tokens=128)
        assert server.http_completions==1
        events=_all_history(runtime,session.session_id)
        assert sum(e.event_type=='model_request_sent' for e in events)==1
        assert sum(e.event_type=='tool_result' for e in events)==1
        assert not any(e.event_type=='model_call_failed' for e in events)


def test_strict_sse_done_guard_cannot_be_requested_without_explicit_private_loopback(make_config,tmp_path):
    from swaag.model import LlamaCppClient, ModelClientError
    with local_native_provider() as (base,server):
        runtime=_runtime(make_config,tmp_path,base)
        with pytest.raises(ModelClientError,match='only on scoped private loopback'):
            runtime.client.send_completion(
                {'messages':[{'role':'user','content':'No model request authorized.'}]},
                require_sse_done=True,private_loopback_only=False,
            )
        assert server.http_completions==0


def test_repair_fully_received_native_final_answer_projection_after_crash_without_any_model_or_tool_replay(make_config,tmp_path):
    """Actual final SSE is durable, but assistant message projection crashes."""
    from swaag.native_loopback_agent import repair_verified_native_final_message_projection_once
    with local_native_provider() as (base,server):
        runtime=_runtime(make_config,tmp_path,base)
        session=runtime.create_or_load_session()
        normal_record=runtime.history.record_event
        def crash_at_assistant_projection(state,kind,payload,*args,**kwargs):
            if kind=='message_added' and payload['message']['role']=='assistant':
                raise OSError('simulated crash after final provider response committed')
            return normal_record(state,kind,payload,*args,**kwargs)
        runtime.history.record_event=crash_at_assistant_projection
        with pytest.raises(OSError,match='simulated crash'):
            _run(runtime,session.session_id)
        assert server.http_completions==2
        before=_all_history(runtime,session.session_id)
        assert before[-1].event_type=='model_response_received'
        assert before[-1].payload['native_final_stream_done'] is True
        assert [e.payload['message']['role'] for e in before if e.event_type=='message_added']==['user']
        last_hash=before[-1].hash

        recovered=AgentRuntime(runtime.config)
        projected=repair_verified_native_final_message_projection_once(
            recovered,session_id=session.session_id,cancel_check=lambda:False,
            native_projection_opt_in=True,
        )
        assert projected.role=='assistant'
        assert projected.content=='The registered calculator returned 42.'
        assert projected.metadata['source_model_response_event_hash']==last_hash
        assert projected.metadata['projection_recovered_after_original_final_commit'] is True
        assert server.http_completions==2
        after=_all_history(recovered,session.session_id)
        assert [e.hash for e in after[:len(before)]]==[e.hash for e in before]
        assert [e.event_type for e in after[-2:]]==['message_added','turn_finished']
        assert after[-2].payload['message']['content']==projected.content
        restored=AgentRuntime(runtime.config).create_or_load_session(session.session_id)
        assert [m.role for m in restored.messages]==['user','assistant']
        assert restored.turn_count==1
        with pytest.raises(NativeToolCallProtocolError,match='Latest original source is not'):
            repair_verified_native_final_message_projection_once(
                AgentRuntime(runtime.config),session_id=session.session_id,
                cancel_check=lambda:False,native_projection_opt_in=True,
            )
        assert server.http_completions==2
        assert sum(e.event_type=='tool_called' for e in after)==1


def test_repair_projection_rejects_new_user_command_or_missing_fresh_authority(make_config,tmp_path):
    from swaag.native_loopback_agent import repair_verified_native_final_message_projection_once
    with local_native_provider() as (base,server):
        runtime=_runtime(make_config,tmp_path,base)
        session=runtime.create_or_load_session()
        regular=runtime.history.record_event
        def fail_once_answer_is_ready(state,kind,payload,*args,**kwargs):
            if kind=='message_added' and payload['message']['role']=='assistant':
                raise OSError('temporary projection outage')
            return regular(state,kind,payload,*args,**kwargs)
        runtime.history.record_event=fail_once_answer_is_ready
        with pytest.raises(OSError):
            _run(runtime,session.session_id)
        assert server.http_completions==2
        other=AgentRuntime(runtime.config)
        with pytest.raises(NativeToolCallProtocolError,match='Explicit native final source projection authority'):
            repair_verified_native_final_message_projection_once(
                other,session_id=session.session_id,cancel_check=lambda:False,
            )
        with pytest.raises(NativeToolCallProtocolError,match='canceled'):
            repair_verified_native_final_message_projection_once(
                other,session_id=session.session_id,cancel_check=lambda:True,
                native_projection_opt_in=True,
            )
        state=other.create_or_load_session(session.session_id)
        other._refresh_state_from_history(state)
        other.history.record_event(state,'message_added',{
            'message':{'role':'user','content':'Change topic, discard previous result.',
                       'created_at':'2026-11-29T03:00:00+00:00','name':None,'metadata':{}},
        })
        with pytest.raises(NativeToolCallProtocolError,match='Latest original source is not'):
            repair_verified_native_final_message_projection_once(
                AgentRuntime(runtime.config),session_id=session.session_id,
                cancel_check=lambda:False,native_projection_opt_in=True,
            )
        assert server.http_completions==2
        messages=AgentRuntime(runtime.config).create_or_load_session(session.session_id).messages
        assert [m.role for m in messages]==['user','user']


def test_repair_projection_rejects_revoked_source_read_root_after_committed_final_response(make_config,tmp_path):
    from swaag.native_loopback_agent import repair_verified_native_final_message_projection_once
    source=tmp_path/'original_read_source.py'
    source.write_text('def test_first(): pass\ndef test_second(): pass\n')
    other=tmp_path/'another_root';other.mkdir()
    with local_native_provider() as (base,server):
        server.mode='python_source_structure'
        server.source_path=str(source)
        runtime=_runtime(make_config,tmp_path,base,tool='python_source_structure',stateful=True,roots=[tmp_path])
        session=runtime.create_or_load_session()
        regular=runtime.history.record_event
        def crash_message_only(state,kind,payload,*args,**kwargs):
            if kind=='message_added' and payload['message']['role']=='assistant':
                raise OSError('original native final response committed but message projection failed')
            return regular(state,kind,payload,*args,**kwargs)
        runtime.history.record_event=crash_message_only
        with pytest.raises(OSError):
            _run(runtime,session.session_id,function_name='python_source_structure')
        assert server.http_completions==2
        events=_all_history(runtime,session.session_id)
        assert events[-1].event_type=='model_response_received'
        assert events[-1].payload['native_final_stream_done'] is True
        assert sum(e.event_type=='filesystem_read' for e in events)==1
        runtime.config.tools.read_roots=[other]
        with pytest.raises(NativeToolCallProtocolError,match='Current native source permission denies projection|Latest original source is not'):
            repair_verified_native_final_message_projection_once(
                AgentRuntime(runtime.config),session_id=session.session_id,
                cancel_check=lambda:False,native_projection_opt_in=True,
            )
        assert server.http_completions==2
        assert len([e for e in _all_history(runtime,session.session_id) if e.event_type=='message_added'])==1
        assert source.read_text()=='def test_first(): pass\ndef test_second(): pass\n'


def test_crash_after_assistant_projection_but_before_turn_finished_recovers_only_accounting(make_config,tmp_path):
    from swaag.native_loopback_agent import repair_verified_native_final_message_projection_once
    with local_native_provider() as (base,server):
        runtime=_runtime(make_config,tmp_path,base)
        session=runtime.create_or_load_session()
        normal=runtime.history.record_event
        def fail_before_accounting(state,kind,payload,*args,**kwargs):
            if kind=='turn_finished':
                raise OSError('simulated crash after native message, before turn counter')
            return normal(state,kind,payload,*args,**kwargs)
        runtime.history.record_event=fail_before_accounting
        with pytest.raises(OSError,match='simulated crash'):
            _run(runtime,session.session_id)
        assert server.http_completions==2
        originals=_all_history(runtime,session.session_id)
        assert originals[-1].event_type=='message_added'
        assert originals[-1].payload['message']['role']=='assistant'
        assert sum(e.event_type=='turn_started' for e in originals)==1
        assert sum(e.event_type=='turn_finished' for e in originals)==0
        assert [m.role for m in AgentRuntime(runtime.config).create_or_load_session(session.session_id).messages]==['user','assistant']
        assert AgentRuntime(runtime.config).create_or_load_session(session.session_id).turn_count==0
        latest=originals[-1].hash

        fresh=AgentRuntime(runtime.config)
        result=repair_verified_native_final_message_projection_once(
            fresh,session_id=session.session_id,cancel_check=lambda:False,
            native_projection_opt_in=True,
        )
        assert result.content=='The registered calculator returned 42.'
        assert server.http_completions==2
        after=_all_history(fresh,session.session_id)
        assert [e.hash for e in after[:len(originals)]]==[e.hash for e in originals]
        assert after[-2].hash==latest
        assert after[-1].event_type=='turn_finished'
        assert after[-1].payload['assistant_text']==result.content
        assert sum(e.event_type=='message_added' for e in after)==2
        assert sum(e.event_type=='turn_finished' for e in after)==1
        restored=AgentRuntime(runtime.config).create_or_load_session(session.session_id)
        assert restored.turn_count==1
        assert [m.role for m in restored.messages]==['user','assistant']
        with pytest.raises(NativeToolCallProtocolError,match='Latest original source is not'):
            repair_verified_native_final_message_projection_once(
                AgentRuntime(runtime.config),session_id=session.session_id,
                cancel_check=lambda:False,native_projection_opt_in=True,
            )
        assert server.http_completions==2
        assert sum(e.event_type=='tool_called' for e in after)==1
