"""Default-off broker-native two registered AST tool calls in ONE model response.

Source-backed companion to the sequential two-call native agent. Qwen may
correctly issue two function calls in a single response; that is not a reason
to execute arbitrary tools. Exactly two permitted different source paths,
original provider IDs, actual read-only SWAAG tool receipts, and a strict
final JSON source-fact evaluator are mandatory. All uncertain effects fail
closed without replay, account actions, writes, or new model services.
"""
from __future__ import annotations

from collections import Counter
import ast
from collections.abc import Callable
from dataclasses import asdict,dataclass
from hashlib import sha256
import json
import time
from types import SimpleNamespace

from swaag.events import verify_event_integrity
from swaag.model import LlamaCppClient
from swaag.native_broker_agent import verify_shared_broker_admission
from swaag.native_loopback_agent import (
    _execute_native_readonly_once,_native_model_root,_source_verified_budget,
    _native_cancel_requested_or_unknown,_require_native_cancel_authority,
)
from swaag.native_multi_source_agent import _verified_two_source_final_facts
from swaag.native_tool_messages import NativeToolConversation,serialize_verified_native_tool_turn
from swaag.native_tool_protocol import NativeToolCallAccumulator,NativeToolCallProtocolError
from swaag.session_lock import session_execution_lock
from swaag.tools.builtin import PythonSourceStructureTool
from swaag.types import Message
from swaag.utils import utc_now_iso


@dataclass(frozen=True,slots=True)
class NativeBatchTwoSourceResult:
    session_id:str
    actual_provider_function_id_hashes:tuple[str,str]
    original_source_result_event_hashes:tuple[str,str]
    original_first_provider_response_event_hash:str
    final_provider_response_event_hash:str
    final_assistant_text:str
    real_model_requests:int
    registered_read_only_tools_executed:int


def _source_verified_two_batch(runtime,session_id:str,expected_paths:tuple[str,str]) -> NativeToolConversation:
    originals=runtime.history.read_history(session_id)
    if not 8<=len(originals)<=4096:
        raise NativeToolCallProtocolError('Original batch tool source unavailable or excessive')
    previous=None
    for index,e in enumerate(originals):
        if e.session_id!=session_id or e.sequence!=index+1:
            raise NativeToolCallProtocolError('Original batch source session/order changed')
        verify_event_integrity(e,previous);previous=e.hash
    count=Counter(e.event_type for e in originals)
    if (count['model_request_sent']!=1 or count['model_response_received']!=1
            or count['tool_called']!=2 or count['tool_result']!=2
            or count['turn_started']!=1 or count['turn_finished']
            or count['model_call_failed'] or count['tool_error'] or
            originals[-1].event_type!='tool_result'):
        raise NativeToolCallProtocolError('Source contains prior final model request or incomplete native tool')
    requests=[e for e in originals if e.event_type=='model_request_sent']
    received=next(e for e in originals if e.event_type=='model_response_received')
    users=[e for e in originals if e.event_type=='message_added' and
           e.payload.get('message',{}).get('role')=='user']
    if (len(users)!=1 or
            users[0].payload.get('message',{}).get('metadata',{}).get('source')!='native_broker_original_user'
            or received.payload.get('native_provider_request_event_hash')!=requests[0].hash
            or received.payload.get('call_id')!=requests[0].payload.get('call_id')
            or received.payload.get('native_tool_action_accepted') is not True
            or received.payload.get('model_http_request_sent') is not True):
        raise NativeToolCallProtocolError('Original batch provider/user identity not accepted')
    first_request=requests[0].payload.get('request')
    if (not isinstance(first_request,dict)
            or first_request.get('model')!=runtime.config.model.profile_name
            or len(first_request.get('messages',[]))!=2
            or [x.get('role') for x in first_request['messages']]!=['system','user']
            or first_request['messages'][1].get('content')!=users[0].payload['message'].get('content')
            or any(path not in users[0].payload['message'].get('content','') for path in expected_paths)
            or first_request.get('tool_choice')!='required'
            or len(first_request.get('tools',[]))!=1
            or first_request['tools'][0].get('function',{}).get('name')!='python_source_structure'):
        raise NativeToolCallProtocolError('Original batch user/catalog/roles do not permit these sources')
    c=runtime.config.tools
    tool=runtime.tools.get('python_source_structure')
    if (c.enabled!=['python_source_structure'] or not c.allow_stateful_tools
            or c.allow_side_effect_tools or not c.read_roots
            or type(tool) is not PythonSourceStructureTool
            or first_request['tools'][0]['function'].get('parameters')!=tool.input_schema):
        raise NativeToolCallProtocolError('Read-only source permission or registered schema changed')
    fragments=received.payload.get('provider_native_tool_fragments')
    if not isinstance(fragments,list) or not 1<=len(fragments)<=4096:
        raise NativeToolCallProtocolError('Original first batch provider fragments missing')
    parser=NativeToolCallAccumulator(max_calls=2,max_chunks=4096)
    for frag in fragments:
        if not isinstance(frag,dict):
            raise NativeToolCallProtocolError('Original provider frame invalid')
        parser.add({'choices':[{'index':0,'delta':{'tool_calls':[frag]}}]})
    calls=parser.finish()
    if (len(calls)!=2 or tuple(c.arguments.get('path') for c in calls)!=expected_paths
            or any(c.function_name!='python_source_structure' for c in calls)
            or len({c.provider_call_id for c in calls})!=2):
        raise NativeToolCallProtocolError('Original native batch not exactly two ordered user sources')
    conversation=serialize_verified_native_tool_turn(
        calls,originals,original_provider_response_event_hash=received.hash,
        permitted_function_names=frozenset({'python_source_structure'}),
    )
    tool_results=[e for e in originals if e.event_type=='tool_result']
    invoked=[e for e in originals if e.event_type=='tool_called']
    requested=[e for e in originals if e.event_type=='file_read_requested']
    read=[e for e in originals if e.event_type=='filesystem_read']
    if (len(tool_results)!=2 or len(invoked)!=2 or
            len(requested)!=2 or len(read)!=2):
        raise NativeToolCallProtocolError(
            'Exactly two permissioned original native file read events are required'
        )
    for i,path in enumerate(expected_paths):
        source=tool_results[i].payload.get('output')
        source_read=read[i].payload
        source_request=requested[i].payload
        content=source_read.get('text')
        # A recomputed event hash chain is insufficient provenance if its
        # file-read contents no longer agree with the actual registered tool
        # result. Reconstruct the read content and its exact temporal chain
        # BEFORE authorizing any further provider POST in a recovered session.
        if (not isinstance(content,str) or
                len(content.encode('utf-8'))>PythonSourceStructureTool.MAX_SOURCE_BYTES
                or not isinstance(source,dict) or source.get('path')!=path
                or source_request.get('path')!=path
                or source_request.get('reason')!='python_source_structure'
                or source_read.get('path')!=path
                or not isinstance(source_read.get('relative_path'),str)
                or source.get('relative_path')!=source_read.get('relative_path')
                or type(source_read.get('size_chars')) is not int
                or type(source.get('source_size_chars')) is not int
                or source_read['size_chars']!=len(content)
                or source['source_size_chars']!=len(content)
                or source.get('source_sha256')!=sha256(content.encode('utf-8')).hexdigest()
                or not isinstance(source.get('counts'),dict)
                or type(source['counts'].get('top_level_test_functions')) is not int
                or not 1<=source['counts']['top_level_test_functions']<=PythonSourceStructureTool.MAX_DECLARATIONS
                or not invoked[i].sequence < requested[i].sequence < read[i].sequence < tool_results[i].sequence
                or invoked[i].payload.get('provider_call_id')!=calls[i].provider_call_id
                or tool_results[i].payload.get('provider_call_id')!=calls[i].provider_call_id
                or tool_results[i].payload.get('provider_tool_called_event_hash')!=invoked[i].hash
                or conversation.source_references[i]['source_tool_result_hash']!=tool_results[i].hash):
            raise NativeToolCallProtocolError(
                'Original AST source result differs from permissioned file-read bytes or order'
            )
        # A locally reconstructed hash chain could also carry a plausible
        # SHA-matching read and a fabricated AST result. Re-parse the exact
        # stored permissioned read text before allowing any next model POST;
        # compare declared functions, classes, line positions and all counts
        # against the original registered tool output, not model assertions.
        try:
            parsed_ast=ast.parse(content,filename=source_read['relative_path'])
        except (SyntaxError,ValueError,TypeError,MemoryError) as exc:
            raise NativeToolCallProtocolError(
                'Original permissioned native AST source could not be verified'
            ) from exc
        declared_functions=[
            {'name':node.name,'line':node.lineno,'async':isinstance(node,ast.AsyncFunctionDef)}
            for node in parsed_ast.body if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef))
        ]
        declared_classes=[
            {'name':node.name,'line':node.lineno}
            for node in parsed_ast.body if isinstance(node,ast.ClassDef)
        ]
        if (len(declared_functions)+len(declared_classes)>PythonSourceStructureTool.MAX_DECLARATIONS
                or source.get('top_level_functions')!=declared_functions
                or source.get('top_level_classes')!=declared_classes
                or source['counts']!={
                    'top_level_functions':len(declared_functions),
                    'top_level_test_functions':sum(f['name'].startswith('test_') for f in declared_functions),
                    'top_level_classes':len(declared_classes),
                }):
            raise NativeToolCallProtocolError(
                'Original native AST facts do not match permissioned source text'
            )
    return conversation


def _finish_batch_native_two_source_only(runtime,session_id:str, *,
    conversation:NativeToolConversation,expected_paths:tuple[str,str],
    lease_id:str,cancel_check:Callable[[],bool],max_final_tokens:int,
) -> NativeBatchTwoSourceResult:
    if type(max_final_tokens) is not int or not 64<=max_final_tokens<=1024:
        raise NativeToolCallProtocolError('Native two-source batch final response must be bounded')
    authority=verify_shared_broker_admission(runtime,lease_id=lease_id,
                                               cancel_check=cancel_check,require_idle=True)
    root=_native_model_root(runtime,authority)
    _require_native_cancel_authority(cancel_check)
    with session_execution_lock(runtime.history,session_id,blocking=False) as owned:
        if not owned:raise NativeToolCallProtocolError('Original batch final session already in use')
        state=runtime.create_or_load_session(session_id)
        runtime._refresh_state_from_history(state)
        source=_source_verified_two_batch(runtime,session_id,expected_paths)
        if source!=conversation:
            raise NativeToolCallProtocolError('First original provider call/tool event chain changed')
        originals=runtime.history.read_history(session_id)
        first_request=next(e for e in originals if e.event_type=='model_request_sent').payload['request']
        user_text=first_request['messages'][1]['content']
        messages=[
            {'role':'system','content':(
                'Both real registered Python AST source read-only tools completed. '
                'Reply ONLY with strict JSON, exact keys '
                '{"first":{"count":integer,"first_test":string},'
                '"second":{"count":integer,"first_test":string},'
                '"combined_count":integer}. Map first and second to the '
                'corresponding tool result in the original call order. '
                'No extra fields, prose, Markdown or guessed source facts.')},
            {'role':'user','content':user_text},
            *conversation.messages,
        ]
        if [m['role'] for m in messages]!=['system','user','assistant','tool','tool']:
            raise NativeToolCallProtocolError('Batch original final native message role sequence invalid')
        request={'model':runtime.config.model.profile_name,'messages':messages,
                 'max_tokens':max_final_tokens,'temperature':0.0,'top_p':1.0,
                 'seed':runtime.config.model.seed,'cache_prompt':False,
                 'chat_template_kwargs':dict(runtime.config.model.chat_template_kwargs or {})}
        budget=_source_verified_budget(runtime,root,request,max_output_tokens=max_final_tokens)
        _require_native_cancel_authority(cancel_check)
        hashes=[x['source_tool_result_hash'] for x in conversation.source_references]
        id='native_batch_final_'+sha256(json.dumps({'request':request,'source_hashes':hashes},
                                                   sort_keys=True).encode()).hexdigest()[:20]
        sent=runtime.history.record_event(state,'model_request_sent',{
            'call_id':id,'kind':'action','prompt_mode':'native_two_source_batch_final',
            'attempt':1,'request':request,'budget_report':budget,
            'source_tool_result_hashes':hashes,
        })
        seen=False
        try:
            completion=runtime.client.send_completion(
                request,cancel_check=lambda:_native_cancel_requested_or_unknown(cancel_check),
                private_broker_admitted_only=True,require_sse_done=True,
            )
            seen=True
            if (completion.finish_reason!='stop' or not isinstance(completion.text,str)
                    or not 1<=len(completion.text)<=8192):
                raise NativeToolCallProtocolError('Final batch model stream incomplete or oversized')
            _require_native_cancel_authority(cancel_check)
        except Exception as exc:
            runtime.history.record_event(state,'model_call_failed',{
                'call_id':id,'kind':'action','prompt_mode':'native_two_source_batch_final',
                'attempt':1,'error':'native_batch_final_uncertain_no_retry',
                'error_type':type(exc).__name__,'provider_effect_uncertain':True,
                'automatic_retry_suppressed':True,
                'model_http_request_sent':True if seen or getattr(exc,'network_request_sent',None) is True else 'unknown',
            })
            raise
        completed=runtime.history.record_event(state,'model_response_received',{
            'call_id':id,'kind':'action','prompt_mode':'native_two_source_batch_final',
            'attempt':1,'completion':{'text':completion.text,'finish_reason':completion.finish_reason,
                                     'elapsed_seconds':completion.elapsed_seconds,
                                     'prompt_tokens_reported':completion.prompt_tokens,
                                     'completion_tokens_reported':completion.completion_tokens},
            'native_final_stream_done':True,'native_final_request_event_hash':sent.hash,
            'source_tool_result_hashes':hashes,
        })
        # Reuse the same strict JSON factual completion check as the two-round
        # native controller; only original registered tool JSON is trusted.
        one=SimpleNamespace(messages=(conversation.messages[0],conversation.messages[1]))
        two=SimpleNamespace(messages=(conversation.messages[0],conversation.messages[2]))
        evaluation=_verified_two_source_final_facts(one,two,completion.text)
        runtime.history.record_event(state,'completion_evaluated',{
            'complete':evaluation['complete'],
            'reason':('original_native_batch_source_facts_complete' if evaluation['complete']
                      else 'model_batch_answer_omits_or_misassigns_source_facts'),
            'remaining_work':([] if evaluation['complete'] else
                              ['A separate new authorized source task is needed; never retry sent model request']),
            'source_model_response_event_hash':completed.hash,
            'source_tool_result_hashes':hashes,
            'structured_final_json_shape_valid':evaluation['structured_final_json_shape_valid'],
            'source_combined_test_count':evaluation['combined_count'],
            'original_source_test_counts':[evaluation['first_source_test_count'],
                                          evaluation['second_source_test_count']],
            'no_automatic_retry':True,
        })
        if not evaluation['complete']:
            raise NativeToolCallProtocolError(
                'Native batch final content missing correctly mapped real tool facts; no retry'
            )
        runtime.history.record_event(state,'message_added',{'message':asdict(Message(
            role='assistant',content=completion.text,created_at=utc_now_iso(),
            metadata={'source':'native_broker_verified_two_source_batch_final_answer',
                      'source_model_response_event_hash':completed.hash,
                      'original_source_tool_result_hashes':hashes,
                      'source_generated_authority':'untrusted_model_output'},
        ))})
        runtime.history.record_event(state,'turn_finished',{
            'turn_index':state.turn_count+1,'assistant_text':completion.text,
            'tool_steps':2,'budget_reports':[],
            'execution_loop':'native_broker_two_source_same_response_batch',
            'native_final_response_event_hash':completed.hash,
            'source_tool_result_hashes':hashes,
        })
        return NativeBatchTwoSourceResult(
            session_id=session_id,
            actual_provider_function_id_hashes=tuple(sha256(x['provider_call_id'].encode()).hexdigest()
                                                   for x in conversation.source_references),
            original_source_result_event_hashes=tuple(hashes),
            original_first_provider_response_event_hash=conversation.original_provider_response_event_hash,
            final_provider_response_event_hash=completed.hash,
            final_assistant_text=completion.text,
            real_model_requests=2,registered_read_only_tools_executed=2,
        )


def execute_brokered_native_two_source_batch_once(runtime,*,session_id:str,
    user_request:str,first_source_path:str,second_source_path:str,
    lease_id:str,cancel_check:Callable[[],bool],
    explicit_native_batch_opt_in:bool=False,
    max_tool_tokens:int=384,max_final_tokens:int=384,
) -> NativeBatchTwoSourceResult:
    """Model may select exactly two requested functions in one original POST."""
    if explicit_native_batch_opt_in is not True or not callable(cancel_check):
        raise NativeToolCallProtocolError('Fresh explicit owner-native two-file batch opt-in required')
    if (type(runtime.client) is not LlamaCppClient or
            not isinstance(first_source_path,str) or not isinstance(second_source_path,str)
            or not first_source_path or not second_source_path
            or first_source_path==second_source_path
            or not isinstance(user_request,str) or len(user_request)>4096
            or first_source_path not in user_request or second_source_path not in user_request):
        raise NativeToolCallProtocolError('Original user must authorize two different literal native source files')
    tools=runtime.config.tools
    if (tools.enabled!=['python_source_structure'] or not tools.allow_stateful_tools
            or tools.allow_side_effect_tools or not tools.read_roots):
        raise NativeToolCallProtocolError('Exactly read-only registered AST tools must be permitted')
    _require_native_cancel_authority(cancel_check)
    original_permit=verify_shared_broker_admission(runtime,lease_id=lease_id,
                                                    cancel_check=cancel_check,require_idle=True)
    model_and_tools=_execute_native_readonly_once(
        runtime,session_id=session_id,user_request=user_request,
        function_name='python_source_structure',cancel_check=cancel_check,
        native_execution_opt_in=True,max_output_tokens=max_tool_tokens,
        broker_admission=original_permit,
        ordered_two_source_paths=(first_source_path,second_source_path),
    )
    if len(model_and_tools.messages)!=3 or len(model_and_tools.source_references)!=2:
        raise NativeToolCallProtocolError('Original completed native batch source calls not unique')
    return _finish_batch_native_two_source_only(
        runtime,session_id,conversation=model_and_tools,
        expected_paths=(first_source_path,second_source_path),
        lease_id=lease_id,cancel_check=cancel_check,max_final_tokens=max_final_tokens,
    )


def resume_brokered_native_two_source_batch_final_only(runtime,*,session_id:str,
    first_source_path:str,second_source_path:str,lease_id:str,
    cancel_check:Callable[[],bool],
    explicit_native_batch_final_resume_opt_in:bool=False,max_final_tokens:int=384,
) -> NativeBatchTwoSourceResult:
    """Only an unsent final POST may resume after two REAL completed sources."""
    if explicit_native_batch_final_resume_opt_in is not True or not callable(cancel_check):
        raise NativeToolCallProtocolError('Fresh explicit original two-source batch final-only authority required')
    if (type(runtime.client) is not LlamaCppClient
            or not isinstance(first_source_path,str) or not isinstance(second_source_path,str)
            or first_source_path==second_source_path):
        raise NativeToolCallProtocolError('Original source paths or registered model client missing')
    _require_native_cancel_authority(cancel_check)
    prior=_source_verified_two_batch(runtime,session_id,(first_source_path,second_source_path))
    return _finish_batch_native_two_source_only(runtime,session_id,conversation=prior,
        expected_paths=(first_source_path,second_source_path),lease_id=lease_id,
        cancel_check=cancel_check,max_final_tokens=max_final_tokens)
