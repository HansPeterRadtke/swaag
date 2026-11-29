"""Read-only, source-grounded native final-resumption eligibility inspector.

This is NOT a broker reservation or permission to send a model request.
It never invokes the model, executes a tool, changes an original event, or
synthesizes a missing result. Its answer is a current source-audit snapshot.
"""
from __future__ import annotations

from collections import Counter
import hashlib

from swaag.events import verify_event_integrity
from swaag.native_tool_protocol import NativeToolCallAccumulator, NativeToolCallProtocolError
from swaag.native_tool_messages import serialize_verified_native_tool_turn
from swaag.tools.builtin import CalculatorTool, PythonSourceStructureTool

_ALLOWED={'calculator':CalculatorTool,'python_source_structure':PythonSourceStructureTool}


def inspect_native_final_resume_source(runtime, session_id: str) -> dict:
    """State of exact original native model/tool chain, no network effects.

    `source_eligible` means *only* that no final provider POST has ever been
    recorded and the local original tool source is uniquely complete. An
    actual resume still independently requires fresh current permissions,
    cancellation, pinned model identity, broker/exchange lease and idle slot.
    """
    report={'session_id':session_id,'source_eligible':False,
            'status':'not_verified','reason':'unexamined',
            'model_request_count':0,'model_response_count':0,
            'tool_called_count':0,'tool_result_count':0,
            'last_source_event_hash':None,
            'requires_new_active_broker_and_project_exchange_admission':True,
            'performs_model_requests':False,'executes_tools':False,'modifies_original_history':False}
    try:
        if not isinstance(session_id,str) or not 1<=len(session_id)<=160:
            raise NativeToolCallProtocolError('Invalid exact session identifier')
        rows=runtime.history.read_history(session_id)
        if not rows or len(rows)>4096:
            raise NativeToolCallProtocolError('Missing or unbounded original session history')
        previous=None
        for index,item in enumerate(rows):
            if item.session_id!=session_id or item.sequence!=index+1:
                raise NativeToolCallProtocolError('Mixed or reordered original source session')
            verify_event_integrity(item,previous)
            previous=item.hash
        report['last_source_event_hash']=rows[-1].hash
        count=Counter(item.event_type for item in rows)
        report.update({'model_request_count':count['model_request_sent'],
                       'model_response_count':count['model_response_received'],
                       'tool_called_count':count['tool_called'],
                       'tool_result_count':count['tool_result']})
        if count['model_request_sent']!=1 or count['model_response_received']!=1:
            raise NativeToolCallProtocolError('One original model tool call required; final request already sent or missing')
        if (count['tool_called']!=1 or count['tool_result']!=1 or count['model_call_failed']
                or count['tool_error'] or count['turn_finished']):
            raise NativeToolCallProtocolError('Original tool result is missing, failed or already completed')
        if rows[-1].event_type!='tool_result':
            raise NativeToolCallProtocolError('Latest source event is not the completed original tool result')
        req=next(e for e in rows if e.event_type=='model_request_sent')
        response=next(e for e in rows if e.event_type=='model_response_received')
        result=rows[-1]
        users=[e for e in rows if e.event_type=='message_added' and
               e.payload.get('message',{}).get('role')=='user']
        if (len(users)!=1 or count['turn_started']!=1 or count['turn_finished']!=0
                or any(e.event_type=='message_added' and e.payload.get('message',{}).get('role')=='assistant'
                       for e in rows)
                or not isinstance(req.payload.get('request'),dict)
                or not isinstance(req.payload['request'].get('messages'),list)
                or len(req.payload['request']['messages'])!=2
                or req.payload['request']['messages'][1].get('content')!=users[0].payload['message'].get('content')
                or users[0].payload['message'].get('metadata',{}).get('source') not in
                   ('native_loopback_original_user','native_broker_original_user')):
            raise NativeToolCallProtocolError('Original user message or native turn context changed')
        if (req.payload.get('prompt_mode')!='native_function' or
                req.payload.get('request',{}).get('model')!=runtime.config.model.profile_name or
                response.payload.get('native_provider_request_event_hash')!=req.hash or
                response.payload.get('native_tool_action_accepted') is not True or
                response.payload.get('model_http_request_sent') is not True or
                len(users)!=1):
            raise NativeToolCallProtocolError('Original native provider request or user authority is not independently linked')
        fragments=response.payload.get('provider_native_tool_fragments')
        if not isinstance(fragments,list) or not 1<=len(fragments)<=4096:
            raise NativeToolCallProtocolError('Original native provider fragments absent')
        parser=NativeToolCallAccumulator(max_calls=1,max_chunks=4096)
        for fragment in fragments:
            if not isinstance(fragment,dict):
                raise NativeToolCallProtocolError('Original provider fragment is malformed')
            parser.add({'choices':[{'index':0,'delta':{'tool_calls':[fragment]}}]})
        calls=parser.finish()
        if len(calls)!=1 or calls[0].function_name not in _ALLOWED:
            raise NativeToolCallProtocolError('Original provider function identity is not permitted')
        original_tool=calls[0]
        offered=req.payload.get('request',{}).get('tools')
        if (not isinstance(offered,list) or len(offered)!=1 or
                req.payload['request'].get('tool_choice')!='required' or
                offered[0].get('type')!='function' or
                not isinstance(offered[0].get('function'),dict) or
                offered[0]['function'].get('name')!=original_tool.function_name):
            raise NativeToolCallProtocolError('Original native provider did not advertise exact function')
        current=runtime.tools.get(original_tool.function_name)
        cfg=runtime.config.tools
        if (type(current) is not _ALLOWED[original_tool.function_name]
                or offered[0]['function'].get('parameters')!=current.input_schema
                or original_tool.function_name not in cfg.enabled
                or cfg.allow_side_effect_tools
                or (original_tool.function_name=='calculator' and cfg.allow_stateful_tools)
                or (original_tool.function_name=='python_source_structure' and
                    (not cfg.allow_stateful_tools or not cfg.read_roots))):
            raise NativeToolCallProtocolError('Current registered read-only tool authority is unavailable')
        if (result.payload.get('provider_call_id')!=original_tool.provider_call_id
                or result.payload.get('provider_response_event_hash')!=response.hash
                or result.payload.get('tool_name')!=original_tool.function_name):
            raise NativeToolCallProtocolError('Native final source result does not match original provider identity')
        matched=[e for e in rows if e.event_type=='tool_called']
        if (len(matched)!=1 or matched[0].payload.get('provider_call_id')!=original_tool.provider_call_id
                or matched[0].payload.get('provider_response_event_hash')!=response.hash
                or result.payload.get('provider_tool_called_event_hash')!=matched[0].hash):
            raise NativeToolCallProtocolError('The original tool invocation/result hash linkage is invalid')
        conversation=serialize_verified_native_tool_turn(
            tuple(calls),rows,
            original_provider_response_event_hash=response.hash,
            permitted_function_names=frozenset({original_tool.function_name}),
        )
        if (len(conversation.source_references)!=1 or
                conversation.source_references[0]['source_tool_result_hash']!=result.hash):
            raise NativeToolCallProtocolError('Source-native tool/result exchange is not exactly complete')
        report.update({'source_eligible':True,'status':'source_eligible_requires_fresh_admission',
                       'reason':'exact accepted original native tool result and no final model POST recorded',
                       'registered_native_function':original_tool.function_name,
                       'source_provider_call_id_sha256':hashlib.sha256(
                           original_tool.provider_call_id.encode()).hexdigest(),
                       'original_tool_result_event_hash':result.hash})
    except Exception as exc:
        report['status']='not_eligible'
        report['reason']=type(exc).__name__+': '+str(exc)[:180]
    return report


def inspect_native_batch_final_resume_source(runtime,session_id:str)->dict:
    """Read-only state of EXACTLY TWO completed source tools, no final POST.

    Returns source eligibility only. It does not reserve model resources,
    assert new owner authorization, send HTTP, rerun a source tool, or change
    the durable original journal. The actual final-only entrypoint must still
    verify the fresh Raspi broker/exchange lease, cancellation and idle slot.
    """
    result={'session_id':session_id,'source_eligible':False,
            'status':'not_verified','reason':'unexamined',
            'native_mode':'two_completed_AST_tools_one_provider_response',
            'model_request_count':0,'model_response_count':0,
            'registered_tool_result_count':0,'prior_result_hashes':[],
            'last_source_event_hash':None,'performs_model_requests':False,
            'executes_tools':False,'modifies_original_history':False,
            'requires_new_active_broker_and_project_exchange_admission':True}
    try:
        from swaag.native_batch_source_agent import _source_verified_two_batch
        if not isinstance(session_id,str) or not 1<=len(session_id)<=160:
            raise NativeToolCallProtocolError('Original session identity malformed')
        events=runtime.history.read_history(session_id)
        if not events or len(events)>4096:
            raise NativeToolCallProtocolError('No bounded original source event chain')
        preceding=None
        for i,event in enumerate(events):
            if event.session_id!=session_id or event.sequence!=i+1:
                raise NativeToolCallProtocolError('Original batch session sequence invalid')
            verify_event_integrity(event,preceding);preceding=event.hash
        result['last_source_event_hash']=events[-1].hash
        counts=Counter(e.event_type for e in events)
        result['model_request_count']=counts['model_request_sent']
        result['model_response_count']=counts['model_response_received']
        result['registered_tool_result_count']=counts['tool_result']
        # A source-preflight denial is an accepted original provider-native
        # function selection with ZERO actual registered tool invocations.
        # Classify the durable refusal separately from a failed model or a
        # completed tool result, without emitting raw source paths or call
        # IDs. It is never resumable or replayable under a fresh lease.
        if (counts['tool_preflight_denied']==1 and
                events[-1].event_type=='tool_preflight_denied'
                and counts['model_request_sent']==counts['model_response_received']==1
                and not counts['tool_called'] and not counts['tool_result']
                and not counts['model_call_failed'] and not counts['tool_error']):
            denied=events[-1].payload
            first_request=next(e for e in events if e.event_type=='model_request_sent')
            response=next(e for e in events if e.event_type=='model_response_received')
            if (denied.get('source_model_response_event_hash')==response.hash
                    and denied.get('source_model_request_event_hash')==first_request.hash
                    and denied.get('registered_tool_attempts')==0
                    and denied.get('native_tool_call_count')==2
                    and denied.get('automatic_retry_suppressed') is True
                    and denied.get('denial_code') in {
                        'registered_tool_scope_or_arguments','registered_tool_schema_or_kind',
                        'source_missing_escaping_or_oversized',
                        'source_same_physical_file_or_changed'}):
                result.update({'status':'not_eligible',
                               'reason':'native_batch_source_preflight_denied',
                               'denial_code':denied['denial_code'],
                               'original_model_request_not_replayable':True,
                               'new_source_task_required':True,
                               'requires_new_active_broker_and_project_exchange_admission':False})
                return result
        if (counts['model_request_sent']!=1 or counts['model_response_received']!=1
                or counts['tool_called']!=2 or counts['tool_result']!=2
                or counts['model_call_failed'] or counts['tool_error']
                or counts['turn_finished'] or events[-1].event_type!='tool_result'):
            raise NativeToolCallProtocolError('Original model/tool sequence is incomplete or final request was sent')
        response=next(e for e in events if e.event_type=='model_response_received')
        fragments=response.payload.get('provider_native_tool_fragments')
        if not isinstance(fragments,list) or not 1<=len(fragments)<=4096:
            raise NativeToolCallProtocolError('Original native batch tool fragments missing')
        parser=NativeToolCallAccumulator(max_calls=2,max_chunks=4096)
        for fragment in fragments:
            if not isinstance(fragment,dict):
                raise NativeToolCallProtocolError('Original source provider fragment malformed')
            parser.add({'choices':[{'index':0,'delta':{'tool_calls':[fragment]}}]})
        calls=parser.finish()
        if (len(calls)!=2 or any(c.function_name!='python_source_structure' for c in calls)
                or len({c.provider_call_id for c in calls})!=2):
            raise NativeToolCallProtocolError('Two original distinct registered source tools required')
        ordered_paths=tuple(call.arguments.get('path') for call in calls)
        if not all(isinstance(path,str) and path for path in ordered_paths):
            raise NativeToolCallProtocolError('Original source path arguments are malformed')
        source=_source_verified_two_batch(runtime,session_id,ordered_paths)
        if (len(source.source_references)!=2 or
                not all(source.source_references[i]['provider_call_id']==calls[i].provider_call_id
                        for i in range(2))):
            raise NativeToolCallProtocolError('Original model-issued identities or source results changed')
        result.update({'source_eligible':True,'status':'source_eligible_requires_fresh_admission',
                       'reason':'two_completed_source_tool_results_with_no_final_provider_request',
                       'prior_result_hashes':[r['source_tool_result_hash'] for r in source.source_references],
                       'original_provider_call_id_sha256':[
                           hashlib.sha256(call.provider_call_id.encode()).hexdigest() for call in calls]})
    except Exception as exc:
        # Never send raw tool IDs, private model endpoints or original user
        # file paths to a casual terminal/owner status message.
        result.update({'status':'not_eligible','reason':type(exc).__name__})
    return result
