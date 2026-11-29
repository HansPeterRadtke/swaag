"""Default-off, broker-admitted two sequential provider-native source readers.

This is a bounded developer acceptance adapter, not the production JSON-action
agent. Every Qwen model POST has a fresh broker/exchange/slot check and source
budget. Both native tool results are actual registered permissioned filesystem
reads in ONE durable SWAAG session with original provider call IDs. No retries
or uncertain effect replay, no writes, no shell, no automatic delegation.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import time

from swaag.events import verify_event_integrity
from swaag.model import LlamaCppClient, ModelNativeToolResponseUnsupported
from swaag.native_broker_agent import verify_shared_broker_admission
from swaag.native_loopback_agent import (
    _execute_native_readonly_once, _native_model_root, _source_verified_budget,
    _require_native_cancel_authority, _native_cancel_requested_or_unknown,
)
from swaag.native_pure_dispatch import execute_verified_native_source_inspection_once
from swaag.native_tool_messages import NativeToolConversation, serialize_verified_native_tool_turn
from swaag.native_tool_protocol import NativeToolCallAccumulator, NativeToolCallProtocolError
from swaag.session_lock import session_execution_lock
from swaag.tools.builtin import PythonSourceStructureTool
from swaag.types import Message
from swaag.utils import utc_now_iso


@dataclass(frozen=True, slots=True)
class NativeTwoSourceResult:
    session_id: str
    original_source_first_result_hash: str
    original_source_second_result_hash: str
    first_provider_call_id: str
    second_provider_call_id: str
    final_assistant_text: str
    final_response_event_hash: str
    model_requests_sent: int
    registered_tool_results: int


def _validated_source(runtime, session_id: str, *, expected_requests: int,
                      expected_results: int, expected_latest: str):
    rows=runtime.history.read_history(session_id)
    if not 4<=len(rows)<=4096:
        raise NativeToolCallProtocolError('Exact bounded original source is missing')
    last=None
    for i,event in enumerate(rows):
        if event.session_id!=session_id or event.sequence!=i+1:
            raise NativeToolCallProtocolError('Original native session sequence changed')
        verify_event_integrity(event,last)
        last=event.hash
    c=Counter(x.event_type for x in rows)
    if (c['model_request_sent']!=expected_requests
            or c['model_response_received']!=expected_requests
            or c['tool_result']!=expected_results
            or c['tool_called']!=expected_results
            or c['model_retry_scheduled'] or c['model_call_failed']
            or c['tool_error'] or c['turn_finished']
            or rows[-1].event_type!=expected_latest
            or c['turn_started']!=1 or
            len([x for x in rows if x.event_type=='message_added'])!=1):
        raise NativeToolCallProtocolError('Source contains unknown or already attempted model/tool effect')
    return rows


def _read_first_native_tool(runtime, rows) -> NativeToolConversation:
    accepted=[x for x in rows if x.event_type=='model_response_received' and
              x.payload.get('native_tool_action_accepted') is True]
    if not accepted:
        raise NativeToolCallProtocolError('No original accepted first native source provider')
    first=accepted[0]
    fragments=first.payload.get('provider_native_tool_fragments')
    if not isinstance(fragments,list) or not 1<=len(fragments)<=4096:
        raise NativeToolCallProtocolError('Original first native provider fragments absent')
    parser=NativeToolCallAccumulator(max_calls=1,max_chunks=4096)
    for f in fragments:
        if not isinstance(f,dict):
            raise NativeToolCallProtocolError('Original first provider function fragment invalid')
        parser.add({'choices':[{'index':0,'delta':{'tool_calls':[f]}}]})
    calls=parser.finish()
    if len(calls)!=1 or calls[0].function_name!='python_source_structure':
        raise NativeToolCallProtocolError('First registered source reader not selected')
    preceding_tool=[x for x in rows if x.event_type=='tool_result' and
                    x.payload.get('provider_response_event_hash')==first.hash]
    if len(preceding_tool)!=1:
        raise NativeToolCallProtocolError('Original first provider source lacks unique tool result')
    prefix=rows[:preceding_tool[0].sequence]
    result=serialize_verified_native_tool_turn(
        calls,prefix,original_provider_response_event_hash=first.hash,
        permitted_function_names=frozenset({'python_source_structure'}),
    )
    if result.source_references[0]['source_tool_result_hash']!=preceding_tool[0].hash:
        raise NativeToolCallProtocolError('First original native reader result hash changed')
    return result


def _original_first_message_source(runtime, rows) -> tuple[str,str]:
    user=[e for e in rows if e.event_type=='message_added' and
          e.payload.get('message',{}).get('role')=='user']
    requests=[e for e in rows if e.event_type=='model_request_sent']
    if len(user)!=1 or not requests:
        raise NativeToolCallProtocolError('Original native request or user message absent')
    source=requests[0].payload.get('request')
    if (not isinstance(source,dict) or source.get('model')!=runtime.config.model.profile_name
            or len(source.get('messages',[]))!=2
            or [m.get('role') for m in source['messages']]!=['system','user']
            or source['messages'][1].get('content')!=user[0].payload['message'].get('content')
            or user[0].payload['message'].get('metadata',{}).get('source')!='native_broker_original_user'):
        raise NativeToolCallProtocolError('Original model/user role source mismatch')
    return source['messages'][0]['content'],source['messages'][1]['content']


def _verify_result_target(rows, expected_path: str, *, nth_result: int) -> str:
    results=[e for e in rows if e.event_type=='tool_result']
    if nth_result>=len(results):
        raise NativeToolCallProtocolError('Required source reader result absent')
    actual=results[nth_result].payload.get('output')
    if (not isinstance(actual,dict) or actual.get('source_sha256') is None
            or actual.get('path')!=expected_path):
        # The actual permitted tool executes only a bounded file read. A
        # provider can select a different path; reject task acceptance rather
        # than substituting a guessed source hash or silently continuing.
        raise NativeToolCallProtocolError('Original native reader inspected wrong source path')
    return results[nth_result].hash


def _native_second_read(runtime,session_id: str, *,first: NativeToolConversation,
                        expected_path: str, lease_id: str,cancel_check: Callable[[],bool],
                        max_output_tokens: int) -> NativeToolConversation:
    if type(max_output_tokens) is not int or not 64<=max_output_tokens<=1024:
        raise NativeToolCallProtocolError('Second native call requires bounded output')
    admitted=verify_shared_broker_admission(runtime,lease_id=lease_id,
                                             cancel_check=cancel_check,require_idle=True)
    root=_native_model_root(runtime,admitted)
    _require_native_cancel_authority(cancel_check)
    with session_execution_lock(runtime.history,session_id,blocking=False) as owned:
        if not owned:
            raise NativeToolCallProtocolError('Native second source session already owned')
        state=runtime.create_or_load_session(session_id)
        runtime._refresh_state_from_history(state)
        prior=_validated_source(runtime,session_id,expected_requests=1,
                                expected_results=1,expected_latest='tool_result')
        restored=_read_first_native_tool(runtime,prior)
        if restored!=first:
            raise NativeToolCallProtocolError('Original native first source result changed before continuation')
        _,user_text=_original_first_message_source(runtime,prior)
        selected=runtime.tools.get('python_source_structure')
        if (type(selected) is not PythonSourceStructureTool
                or 'python_source_structure' not in runtime.config.tools.enabled
                or not runtime.config.tools.allow_stateful_tools
                or runtime.config.tools.allow_side_effect_tools
                or not runtime.config.tools.read_roots):
            raise NativeToolCallProtocolError('Second native reader registered source authority revoked')
        messages=[
            {'role':'system','content':(
                'Continue the exact same original user task. One registered, real '
                'Python AST source inspection has completed, and its original '
                'assistant/tool messages follow. Call ONLY the advertised '
                'python_source_structure now, exactly once, with path '
                +expected_path+'. Do not invent a result or call another tool.')},
            {'role':'user','content':user_text},
            *first.messages,
        ]
        if [m['role'] for m in messages]!=['system','user','assistant','tool']:
            raise NativeToolCallProtocolError('Second native source tool context has wrong model roles')
        request={'model':runtime.config.model.profile_name,'messages':messages,
                 'tools':[{'type':'function','function':{
                     'name':selected.name,'description':selected.description,
                     'parameters':selected.input_schema}}],
                 'tool_choice':'required','max_tokens':max_output_tokens,
                 'temperature':0.0,'top_p':1.0,'seed':runtime.config.model.seed,
                 'cache_prompt':False,
                 'chat_template_kwargs':dict(runtime.config.model.chat_template_kwargs or {})}
        budget=_source_verified_budget(runtime,root,request,max_output_tokens=max_output_tokens)
        _require_native_cancel_authority(cancel_check)
        original_id=sha256(json.dumps({'request':request,'prior_result':first.source_references[0]['source_tool_result_hash']},
                                      sort_keys=True).encode()).hexdigest()[:24]
        sent=runtime.history.record_event(state,'model_request_sent',{
            'call_id':'native_second_'+original_id,'kind':'action','prompt_mode':'native_function',
            'attempt':1,'request':request,'budget_report':budget,
            'prior_verified_source_tool_result_hash':first.source_references[0]['source_tool_result_hash'],
        })
        original_tool_error: ModelNativeToolResponseUnsupported | None=None
        second_observed=False
        clock=time.monotonic()
        try:
            try:
                completion=runtime.client.send_completion(
                    request,cancel_check=lambda:_native_cancel_requested_or_unknown(cancel_check),
                    private_broker_admitted_only=True,
                )
            except ModelNativeToolResponseUnsupported as exc:
                original_tool_error=exc
                if (exc.detail!='provider_tool_calls_without_native_action_contract'
                        or exc.native_finish_reason!='tool_calls'
                        or exc.native_stream_done_received is not True
                        or len(exc.calls)!=1 or exc.calls[0].function_name!='python_source_structure'):
                    raise NativeToolCallProtocolError('Second native provider function was not complete/advertised') from exc
                parser=NativeToolCallAccumulator(max_calls=1,max_chunks=4096)
                for f in exc.original_native_fragments:
                    parser.add({'choices':[{'index':0,'delta':{'tool_calls':[f]}}]})
                if parser.finish()!=exc.calls:
                    raise NativeToolCallProtocolError('Second provider original fragments changed')
                call=exc.calls[0]
                if call.provider_call_id==first.source_references[0]['provider_call_id']:
                    raise NativeToolCallProtocolError('Second provider reused original function call ID')
                if call.arguments.get('path')!=expected_path:
                    raise NativeToolCallProtocolError('Second provider selected wrong source file')
            else:
                second_observed=True
                raise NativeToolCallProtocolError('Second required native source tool call was replaced by text')
        except Exception as exc:
            runtime.history.record_event(state,'model_call_failed',{
                'call_id':sent.payload['call_id'],'kind':'action','prompt_mode':'native_function',
                'attempt':1,'error':'native_second_provider_oneuse_unverified_no_retry',
                'error_type':type(exc).__name__,'automatic_retry_suppressed':True,
                'provider_effect_uncertain':True,
                'model_http_request_sent':(True if original_tool_error is not None or second_observed
                                           or getattr(exc,'network_request_sent',None) is True else 'unknown'),
                'source_second_request_event_hash':sent.hash,
            })
            raise
        assert original_tool_error is not None
        response=runtime.history.record_event(state,'model_response_received',{
            'call_id':sent.payload['call_id'],'kind':'action','prompt_mode':'native_function',
            'attempt':1,'completion':{
                'text':'provider_native_tool_call_received','finish_reason':'tool_calls',
                'original_native_transport_seconds':round(time.monotonic()-clock,4),
                'native_model_prompt_tokens_reported':original_tool_error.native_prompt_tokens_reported,
                'native_model_output_tokens_reported':original_tool_error.native_completion_tokens_reported,
                'native_model_provider_stream_seconds':original_tool_error.native_transport_elapsed_seconds,
            },'native_tool_action_accepted':True,'model_http_request_sent':True,
            'native_provider_request_event_hash':sent.hash,
            'provider_native_tool_calls':[call.bounded_metadata()],
            'provider_native_tool_fragments':list(original_tool_error.original_native_fragments),
            'prior_verified_source_tool_result_hash':first.source_references[0]['source_tool_result_hash'],
        })
    # The existing native dispatcher independently locks, verifies the full
    # original chain, checks current registry and executes one actual tool.
    # It is now explicitly allowed to reverify one completed earlier call.
    return execute_verified_native_source_inspection_once(
        runtime,session_id=session_id,calls=(call,),
        original_provider_response_event_hash=response.hash,
        permitted_function_names=frozenset({'python_source_structure'}),
        native_execution_opt_in=True,cancel_check=cancel_check,
        allow_one_prior_completed_native_tool=True,
    )


def _verified_two_source_final_facts(first: NativeToolConversation,
                                     second: NativeToolConversation,
                                     model_text: str) -> dict:
    """Exact structured result, tied to the correct original AST source.

    The native model may complete its stream yet omit, swap or contradict the
    original tool facts. A fully formed `stop` is not a successful task. No
    second model/evaluator call and no replay of that sent provider request.
    """
    readings=[]
    for conversation in (first,second):
        if len(conversation.messages)!=2 or conversation.messages[1].get('role')!='tool':
            raise NativeToolCallProtocolError('Original native AST tool role evidence missing')
        try:
            original=json.loads(conversation.messages[1]['content'])
        except (ValueError,TypeError,UnicodeError) as exc:
            raise NativeToolCallProtocolError('Original native tool result is not valid JSON') from exc
        counts=original.get('counts',{}) if isinstance(original,dict) else {}
        value=counts.get('top_level_test_functions') if isinstance(counts,dict) else None
        functions=original.get('top_level_functions') if isinstance(original,dict) else None
        if (type(value) is not int or not 1<=value<=4096 or
                not isinstance(functions,list) or len(functions)>4096):
            raise NativeToolCallProtocolError('Original registered AST result has no bounded test count')
        names=[f.get('name') for f in functions if isinstance(f,dict)
               and isinstance(f.get('name'),str) and f['name'].startswith('test_')]
        if len(names)!=value or not names:
            raise NativeToolCallProtocolError('Native AST source test count differs from original declarations')
        readings.append({'count':value,'first_test':names[0]})
    combined=readings[0]['count']+readings[1]['count']
    if not isinstance(model_text,str) or len(model_text)>8192:
        raise NativeToolCallProtocolError('Final model content cannot be source-verified')
    def reject_duplicate_json_keys(pairs):
        result={}
        for name,value in pairs:
            if name in result:
                raise ValueError('Duplicate native final JSON field')
            result[name]=value
        return result
    def reject_nonfinite(_):
        raise ValueError('Nonfinite number in native final source answer')
    try:
        answer=json.loads(model_text,object_pairs_hook=reject_duplicate_json_keys,
                          parse_constant=reject_nonfinite)
    except (ValueError,TypeError,UnicodeError,RecursionError):
        answer=None
    shape=(isinstance(answer,dict) and set(answer)=={'first','second','combined_count'}
           and isinstance(answer.get('first'),dict) and
           set(answer['first'])=={'count','first_test'}
           and isinstance(answer.get('second'),dict) and
           set(answer['second'])=={'count','first_test'}
           and type(answer.get('combined_count')) is int)
    first_correct=bool(shape and type(answer['first']['count']) is int
                       and answer['first']==readings[0])
    second_correct=bool(shape and type(answer['second']['count']) is int
                        and answer['second']==readings[1])
    combined_correct=bool(shape and answer['combined_count']==combined)
    return {'complete':bool(shape and first_correct and second_correct and combined_correct),
            'structured_final_json_shape_valid':bool(shape),
            'first_source_test_count':readings[0]['count'],
            'second_source_test_count':readings[1]['count'],
            'combined_count':combined,'first_name_present':first_correct,
            'second_name_present':second_correct,'combined_count_present':combined_correct}


def _native_final_two_sources(runtime,session_id: str, *, first: NativeToolConversation,
                              second: NativeToolConversation, lease_id: str,
                              cancel_check: Callable[[],bool],max_output_tokens: int) -> NativeTwoSourceResult:
    if type(max_output_tokens) is not int or not 64<=max_output_tokens<=1024:
        raise NativeToolCallProtocolError('Final two-reader native answer requires bounded output')
    admitted=verify_shared_broker_admission(runtime,lease_id=lease_id,
                                             cancel_check=cancel_check,require_idle=True)
    root=_native_model_root(runtime,admitted)
    _require_native_cancel_authority(cancel_check)
    with session_execution_lock(runtime.history,session_id,blocking=False) as owned:
        if not owned:
            raise NativeToolCallProtocolError('Native final two-reader source session already owned')
        state=runtime.create_or_load_session(session_id)
        runtime._refresh_state_from_history(state)
        rows=_validated_source(runtime,session_id,expected_requests=2,
                               expected_results=2,expected_latest='tool_result')
        restored=_read_first_native_tool(runtime,rows)
        if restored!=first:
            raise NativeToolCallProtocolError('Original first tool source changed before final')
        second_response=[e for e in rows if e.event_type=='model_response_received'][-1]
        fragments=second_response.payload.get('provider_native_tool_fragments')
        if not isinstance(fragments,list) or not 1<=len(fragments)<=4096:
            raise NativeToolCallProtocolError('Second original source missing actual provider fragments')
        parser=NativeToolCallAccumulator(max_calls=1,max_chunks=4096)
        for f in fragments:
            parser.add({'choices':[{'index':0,'delta':{'tool_calls':[f]}}]})
        parsed=parser.finish()
        if len(parsed)!=1 or parsed[0].function_name!='python_source_structure':
            raise NativeToolCallProtocolError('Second registered source tool identity missing')
        restored_second=serialize_verified_native_tool_turn(
            parsed,rows,original_provider_response_event_hash=second_response.hash,
            permitted_function_names=frozenset({'python_source_structure'}),
            max_prior_completed_native_calls=1,
        )
        if restored_second!=second:
            raise NativeToolCallProtocolError('Second native read result changed before final model request')
        _,user_text=_original_first_message_source(runtime,rows)
        if first.source_references[0]['provider_call_id']==second.source_references[0]['provider_call_id']:
            raise NativeToolCallProtocolError('Provider reused native ID across source reader steps')
        messages=[
            {'role':'system','content':(
                'Both permitted real Python AST source readers completed. Answer '
                'the original user request using ONLY their genuine tool results. '
                'Return ONLY strict JSON with exact keys: '
                '{"first":{"count":integer,"first_test":string},'
                '"second":{"count":integer,"first_test":string},'
                '"combined_count":integer}. No Markdown, extra fields or prose. '
                'The first and second entries MUST match their corresponding '
                'original source files. Do not invent facts.')},
            {'role':'user','content':user_text},*first.messages,*second.messages,
        ]
        if [m['role'] for m in messages]!=['system','user','assistant','tool','assistant','tool']:
            raise NativeToolCallProtocolError('Native final two-tool model role order invalid')
        request={'model':runtime.config.model.profile_name,'messages':messages,
                 'max_tokens':max_output_tokens,'temperature':0.0,'top_p':1.0,
                 'seed':runtime.config.model.seed,'cache_prompt':False,
                 'chat_template_kwargs':dict(runtime.config.model.chat_template_kwargs or {})}
        budget=_source_verified_budget(runtime,root,request,max_output_tokens=max_output_tokens)
        _require_native_cancel_authority(cancel_check)
        first_hash=first.source_references[0]['source_tool_result_hash']
        second_hash=second.source_references[0]['source_tool_result_hash']
        call_id='native_two_source_final_'+sha256(json.dumps(
            {'request':request,'results':[first_hash,second_hash]},sort_keys=True).encode()).hexdigest()[:20]
        sent=runtime.history.record_event(state,'model_request_sent',{
            'call_id':call_id,'kind':'action','prompt_mode':'native_two_source_final_answer',
            'attempt':1,'request':request,'budget_report':budget,
            'source_tool_result_hashes':[first_hash,second_hash],
        })
        started=time.monotonic()
        result_received=False
        try:
            completion=runtime.client.send_completion(
                request,cancel_check=lambda:_native_cancel_requested_or_unknown(cancel_check),
                private_broker_admitted_only=True,require_sse_done=True,
            )
            result_received=True
            if (completion.finish_reason!='stop' or
                    not isinstance(completion.text,str) or not 1<=len(completion.text)<=8192):
                raise NativeToolCallProtocolError('Second source native final response was not complete')
            _require_native_cancel_authority(cancel_check)
        except Exception as exc:
            runtime.history.record_event(state,'model_call_failed',{
                'call_id':call_id,'kind':'action','prompt_mode':'native_two_source_final_answer',
                'attempt':1,'error':'native_two_source_final_uncertain_never_replay',
                'error_type':type(exc).__name__,'provider_effect_uncertain':True,
                'automatic_retry_suppressed':True,
                'model_http_request_sent':(True if result_received or getattr(exc,'network_request_sent',None) is True else 'unknown'),
                'source_final_request_event_hash':sent.hash,
            })
            raise
        accepted=runtime.history.record_event(state,'model_response_received',{
            'call_id':call_id,'kind':'action','prompt_mode':'native_two_source_final_answer',
            'attempt':1,'completion':{
                'text':completion.text,'finish_reason':completion.finish_reason,
                'elapsed_seconds':completion.elapsed_seconds,
                'prompt_tokens_reported':completion.prompt_tokens,
                'completion_tokens_reported':completion.completion_tokens,
            },'native_final_stream_done':True,
            'native_final_request_event_hash':sent.hash,
            'source_tool_result_hashes':[first_hash,second_hash],
        })
        evaluation=_verified_two_source_final_facts(first,second,completion.text)
        runtime.history.record_event(state,'completion_evaluated',{
            'complete':evaluation['complete'],
            'source_model_response_event_hash':accepted.hash,
            'source_tool_result_hashes':[first_hash,second_hash],
            'exact_two_native_registered_read_results':True,
            'source_test_count_values':[
                evaluation['first_source_test_count'],evaluation['second_source_test_count']],
            'source_combined_test_count':evaluation['combined_count'],
            'model_has_first_source_name_and_count':evaluation['first_name_present'],
            'model_has_second_source_name_and_count':evaluation['second_name_present'],
            'model_has_combined_count':evaluation['combined_count_present'],
            'structured_final_json_shape_valid':evaluation['structured_final_json_shape_valid'],
            'reason':('registered_native_source_facts_present' if evaluation['complete']
                      else 'final_answer_does_not_contain_exact_registered_source_facts'),
            'remaining_work':([] if evaluation['complete'] else
                              ['Obtain a new, separately authorized original model result; '
                               'do not retry the already sent native final request.']),
            'no_automatic_model_retry':True,
        })
        if not evaluation['complete']:
            raise NativeToolCallProtocolError(
                'Native two-source final model response omitted required real tool facts; no retry'
            )
        runtime.history.record_event(state,'message_added',{'message':asdict(Message(
            role='assistant',content=completion.text,created_at=utc_now_iso(),
            metadata={'source':'native_broker_verified_two_source_final_answer',
                      'source_model_response_event_hash':accepted.hash,
                      'source_tool_result_hashes':[first_hash,second_hash],
                      'source_generated_authority':'untrusted_model_output'},
        ))})
        runtime.history.record_event(state,'turn_finished',{
            'turn_index':state.turn_count+1,'assistant_text':completion.text,
            'tool_steps':2,'budget_reports':[],
            'execution_loop':'native_broker_two_source_readers',
            'native_final_response_event_hash':accepted.hash,
            'source_tool_result_hashes':[first_hash,second_hash],
        })
        return NativeTwoSourceResult(
            session_id=session_id,original_source_first_result_hash=first_hash,
            original_source_second_result_hash=second_hash,
            first_provider_call_id=first.source_references[0]['provider_call_id'],
            second_provider_call_id=second.source_references[0]['provider_call_id'],
            final_assistant_text=completion.text,
            final_response_event_hash=accepted.hash,
            model_requests_sent=3,registered_tool_results=2,
        )


def execute_brokered_two_native_source_inspections_once(
    runtime, *, session_id: str,user_request: str,first_source_path: str,
    second_source_path: str,lease_id: str,cancel_check: Callable[[],bool],
    explicit_two_step_opt_in: bool=False,max_tool_tokens: int=256,
    max_final_tokens: int=256,
) -> NativeTwoSourceResult:
    """ONE new user turn, two actual sequential provider-native AST tools.

    There is no implicit retry after any uncertain model or tool action.
    Reopening a session with a previous model effect must not replay it.
    """
    if explicit_two_step_opt_in is not True or not callable(cancel_check):
        raise NativeToolCallProtocolError('Explicit new broker-native two-reader authorization required')
    if (type(runtime.client) is not LlamaCppClient or
            not isinstance(first_source_path,str) or
            not isinstance(second_source_path,str) or
            not first_source_path or not second_source_path or first_source_path==second_source_path):
        raise NativeToolCallProtocolError('Two distinct literal read-only native source paths required')
    if (not isinstance(user_request,str) or not 1<=len(user_request)<=4096
            or first_source_path not in user_request or second_source_path not in user_request):
        raise NativeToolCallProtocolError('Exact original user task must identify both sources')
    allowed=runtime.config.tools
    if (allowed.enabled!=['python_source_structure'] or not allowed.allow_stateful_tools
            or allowed.allow_side_effect_tools or not allowed.read_roots):
        raise NativeToolCallProtocolError('Only registered source-inspection reads are permitted')
    _require_native_cancel_authority(cancel_check)
    one=verify_shared_broker_admission(runtime,lease_id=lease_id,
                                       cancel_check=cancel_check,require_idle=True)
    first=_execute_native_readonly_once(
        runtime,session_id=session_id,user_request=user_request,
        function_name='python_source_structure',cancel_check=cancel_check,
        native_execution_opt_in=True,max_output_tokens=max_tool_tokens,
        broker_admission=one,
    )
    rows=_validated_source(runtime,session_id,expected_requests=1,
                           expected_results=1,expected_latest='tool_result')
    first_hash=_verify_result_target(rows,first_source_path,nth_result=0)
    if first.source_references[0]['source_tool_result_hash']!=first_hash:
        raise NativeToolCallProtocolError('First model selected wrong or modified source')
    second=_native_second_read(
        runtime,session_id,first=first,expected_path=second_source_path,
        lease_id=lease_id,cancel_check=cancel_check,max_output_tokens=max_tool_tokens,
    )
    rows=_validated_source(runtime,session_id,expected_requests=2,
                           expected_results=2,expected_latest='tool_result')
    second_hash=_verify_result_target(rows,second_source_path,nth_result=1)
    if second.source_references[0]['source_tool_result_hash']!=second_hash:
        raise NativeToolCallProtocolError('Second model selected wrong or modified source')
    return _native_final_two_sources(runtime,session_id,first=first,second=second,
                                     lease_id=lease_id,cancel_check=cancel_check,
                                     max_output_tokens=max_final_tokens)


def resume_brokered_two_native_source_inspections_after_first_once(
    runtime, *, session_id: str, first_source_path: str,
    second_source_path: str, lease_id: str,
    cancel_check: Callable[[],bool],
    explicit_two_step_resume_opt_in: bool=False,
    max_tool_tokens: int=256,max_final_tokens: int=256,
) -> NativeTwoSourceResult:
    """Resume ONLY the never-sent second model request after a real first tool.

    This does not send the original first provider request, does not execute
    its tool again, and does not accept a previous second-model POST even if
    its result is missing or uncertain. Fresh broker/exchange/idle checks
    occur independently in _native_second_read and _native_final_two_sources.
    """
    if explicit_two_step_resume_opt_in is not True or not callable(cancel_check):
        raise NativeToolCallProtocolError('Fresh explicit native two-source continuation authority required')
    if (type(runtime.client) is not LlamaCppClient
            or not isinstance(first_source_path,str) or not isinstance(second_source_path,str)
            or not first_source_path or not second_source_path
            or first_source_path==second_source_path):
        raise NativeToolCallProtocolError('Exact distinct original source paths are required to resume')
    c=runtime.config.tools
    if (c.enabled!=['python_source_structure'] or c.allow_side_effect_tools
            or not c.allow_stateful_tools or not c.read_roots):
        raise NativeToolCallProtocolError('Original registered native source authority revoked')
    _require_native_cancel_authority(cancel_check)
    originals=_validated_source(runtime,session_id,expected_requests=1,
                                expected_results=1,expected_latest='tool_result')
    _,user_text=_original_first_message_source(runtime,originals)
    if first_source_path not in user_text or second_source_path not in user_text:
        raise NativeToolCallProtocolError('Original user request does not authorize these source files')
    source_hash=_verify_result_target(originals,first_source_path,nth_result=0)
    first=_read_first_native_tool(runtime,originals)
    if first.source_references[0]['source_tool_result_hash']!=source_hash:
        raise NativeToolCallProtocolError('Original first provider-native tool source changed')
    second=_native_second_read(
        runtime,session_id,first=first,expected_path=second_source_path,
        lease_id=lease_id,cancel_check=cancel_check,max_output_tokens=max_tool_tokens,
    )
    updated=_validated_source(runtime,session_id,expected_requests=2,
                              expected_results=2,expected_latest='tool_result')
    second_hash=_verify_result_target(updated,second_source_path,nth_result=1)
    if second.source_references[0]['source_tool_result_hash']!=second_hash:
        raise NativeToolCallProtocolError('Second resumed native read source is not authoritative')
    return _native_final_two_sources(
        runtime,session_id,first=first,second=second,
        lease_id=lease_id,cancel_check=cancel_check,max_output_tokens=max_final_tokens,
    )


def resume_brokered_two_native_final_answer_only_once(
    runtime, *, session_id: str, first_source_path: str,
    second_source_path: str, lease_id: str,
    cancel_check: Callable[[],bool],
    explicit_two_source_final_resume_opt_in: bool=False,
    max_final_tokens: int=256,
) -> NativeTwoSourceResult:
    """Resume an unissued final POST only after TWO completed original tools.

    A final model_request_sent already in the journal, even if the stream
    failed, makes this source permanently ineligible for another POST.
    """
    if explicit_two_source_final_resume_opt_in is not True or not callable(cancel_check):
        raise NativeToolCallProtocolError('Fresh explicit native two-source final-only authority required')
    if (type(runtime.client) is not LlamaCppClient
            or not isinstance(first_source_path,str) or
            not isinstance(second_source_path,str)
            or not first_source_path or not second_source_path
            or first_source_path==second_source_path):
        raise NativeToolCallProtocolError('Only first-party client and two distinct original source paths permitted')
    c=runtime.config.tools
    if (c.enabled!=['python_source_structure'] or not c.allow_stateful_tools
            or c.allow_side_effect_tools or not c.read_roots):
        raise NativeToolCallProtocolError('Original native filesystem read permission revoked')
    _require_native_cancel_authority(cancel_check)
    rows=_validated_source(runtime,session_id,expected_requests=2,
                           expected_results=2,expected_latest='tool_result')
    _,user_text=_original_first_message_source(runtime,rows)
    if first_source_path not in user_text or second_source_path not in user_text:
        raise NativeToolCallProtocolError('Original two-source user authority changed')
    first_hash=_verify_result_target(rows,first_source_path,nth_result=0)
    second_hash=_verify_result_target(rows,second_source_path,nth_result=1)
    first=_read_first_native_tool(runtime,rows)
    second_response=[e for e in rows if e.event_type=='model_response_received'][-1]
    fragments=second_response.payload.get('provider_native_tool_fragments')
    if not isinstance(fragments,list) or not 1<=len(fragments)<=4096:
        raise NativeToolCallProtocolError('Second original provider fragments unavailable')
    parser=NativeToolCallAccumulator(max_calls=1,max_chunks=4096)
    for f in fragments:
        if not isinstance(f,dict):
            raise NativeToolCallProtocolError('Second original provider frame invalid')
        parser.add({'choices':[{'index':0,'delta':{'tool_calls':[f]}}]})
    calls=parser.finish()
    if len(calls)!=1 or calls[0].function_name!='python_source_structure':
        raise NativeToolCallProtocolError('Second native source reader call missing')
    second=serialize_verified_native_tool_turn(
        calls,rows,original_provider_response_event_hash=second_response.hash,
        permitted_function_names=frozenset({'python_source_structure'}),
        max_prior_completed_native_calls=1,
    )
    if (first.source_references[0]['source_tool_result_hash']!=first_hash or
            second.source_references[0]['source_tool_result_hash']!=second_hash):
        raise NativeToolCallProtocolError('Original native source results changed before final')
    return _native_final_two_sources(
        runtime,session_id,first=first,second=second,
        lease_id=lease_id,cancel_check=cancel_check,max_output_tokens=max_final_tokens,
    )
