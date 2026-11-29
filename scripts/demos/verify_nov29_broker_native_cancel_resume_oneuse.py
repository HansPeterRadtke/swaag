#!/usr/bin/env python3
"""Independently verify one real cancelled-native-tool and fresh-process final.

Pure source and Git reads only. Never sends HTTP, runs a model/tool, recovers
by retrying or changes original first/final evidence. The caller owns the
exact separated first-vs-resume resource broker receipts externally.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import subprocess

from swaag.events import verify_event_integrity
from swaag.native_tool_protocol import NativeToolCallAccumulator
from swaag.tools.builtin import CalculatorTool
from swaag.types import HistoryEvent
from scripts.demos.nov29_broker_native_cancel_resume_oneuse import (
    SCHEMA,SESSION,SOURCES,EXPRESSION,EXPECTED_RESULT,TASK,MODEL,URL,sha,
)


def _equivalent_exact_expression(raw: str) -> bool:
    if not isinstance(raw,str) or not 1<=len(raw)<=128:
        return False
    try:
        return ast.dump(ast.parse(raw,mode='eval'),include_attributes=False)==ast.dump(
            ast.parse(EXPRESSION,mode='eval'),include_attributes=False)
    except (ValueError,TypeError,RecursionError,SyntaxError):
        return False


def check(repo: Path,folder: Path) -> dict:
    if (not repo.is_absolute() or not repo.is_dir() or repo.is_symlink()
            or not folder.is_absolute() or not folder.is_dir() or folder.is_symlink()):
        raise ValueError('Exact clean original source/evidence roots required')
    manifest=json.loads((folder/'manifest.json').read_text())
    required=manifest.get('source_sha256')
    if (manifest.get('schema')!=SCHEMA or manifest.get('source_repo')!=str(repo)
            or manifest.get('task_sha256')!=sha((folder/'task.txt').read_bytes())
            or (folder/'task.txt').read_text()!=TASK
            or manifest.get('config_sha256')!=sha((folder/'config.toml').read_bytes())
            or manifest.get('model_alias')!=MODEL or manifest.get('model_url')!=URL
            or manifest.get('tool_name')!='calculator'
            or manifest.get('native_tool_schema_sha256')!=sha(json.dumps(CalculatorTool.input_schema,sort_keys=True).encode())
            or manifest.get('expression')!=EXPRESSION
            or manifest.get('expected_result')!=EXPECTED_RESULT
            or manifest.get('side_effect_tools_allowed') is not False
            or manifest.get('two_separately_broker_admitted_processes') is not True
            or manifest.get('original_first_lease_must_differ_from_resumed_second_lease') is not True
            or not isinstance(required,dict) or set(required)!=set(SOURCES)):
        raise ValueError('Original source or registered tool authority manifest invalid')
    for name in SOURCES:
        source=subprocess.check_output(['git','-C',str(repo),'show',manifest['source_revision']+':'+name],timeout=12)
        if sha(source)!=required[name]:
            raise ValueError('Original source revision/blob content not independently verified')
    first=json.loads((folder/'first-result.json').read_text())
    resume=json.loads((folder/'resume-result.json').read_text())
    start=json.loads((folder/'first-started.json').read_text())
    second=json.loads((folder/'resume-started.json').read_text())
    if (start.get('source_revision')!=manifest['source_revision'] or
            start.get('first_lease_id')!=first.get('first_lease_id') or
            start.get('original_owner')!='owner-20261128-swaag-core' or
            start.get('one_use_source_committed_before_provider_post') is not True or
            start.get('pid')!=first.get('original_process_pid') or
            second.get('source_revision')!=manifest['source_revision'] or
            second.get('first_lease_id')!=start['first_lease_id'] or
            second.get('resume_lease_id')!=resume.get('resume_lease_id') or
            second.get('resume_lease_id')==start['first_lease_id'] or
            second.get('owner')!='owner-20261128-swaag-core' or
            second.get('new_final_only_oneuse_effect_committed_before_model_post') is not True or
            second.get('source_last_event_hash')!=first.get('last_event_hash')):
        raise ValueError('Distinct original first/resume process lease identity or markers invalid')
    files=list((folder/'sessions').glob('*/complete_history.jsonl'))
    if (len(files)!=1 or files[0].is_symlink() or files[0].stat().st_size>60_000_000):
        raise ValueError('Exactly one original bounded event journal required')
    original=files[0].read_bytes()
    rows=[json.loads(line) for line in original.decode().splitlines() if line.strip()]
    if not 9<=len(rows)<=4096:
        raise ValueError('Native original and resumed event journal missing or unbounded')
    prev=None
    for index,row in enumerate(rows):
        e=HistoryEvent(**row)
        if row.get('sequence')!=index+1 or row.get('session_id')!=SESSION:
            raise ValueError('Mixed native original event session or sequence')
        verify_event_integrity(e,prev)
        prev=e.hash
    c=Counter(r['type'] for r in rows)
    request=[r for r in rows if r['type']=='model_request_sent']
    response=[r for r in rows if r['type']=='model_response_received']
    called=[r for r in rows if r['type']=='tool_called']
    tool=[r for r in rows if r['type']=='tool_result']
    users=[r for r in rows if r['type']=='message_added' and r['payload'].get('message',{}).get('role')=='user']
    assistants=[r for r in rows if r['type']=='message_added' and r['payload'].get('message',{}).get('role')=='assistant']
    original_request=request[0]['payload'].get('request') if request else {}
    final_request=request[-1]['payload'].get('request') if request else {}
    original_response=response[0]['payload'] if response else {}
    final_response=response[-1]['payload'] if response else {}
    original_model_fragments=original_response.get('provider_native_tool_fragments')
    parsed=None
    if isinstance(original_model_fragments,list) and 1<=len(original_model_fragments)<=4096:
        try:
            processor=NativeToolCallAccumulator(max_calls=1,max_chunks=4096)
            for fragment in original_model_fragments:
                processor.add({'choices':[{'index':0,'delta':{'tool_calls':[fragment]}}]})
            calls=processor.finish()
            if len(calls)==1:parsed=calls[0]
        except (TypeError,ValueError,RuntimeError):
            pass
    output=tool[0]['payload'].get('output') if tool else None
    answer=(final_response.get('completion') or {}).get('text')
    before_events=[r for r in rows if r['sequence']<=tool[0]['sequence']] if tool else []
    original_count=Counter(r['type'] for r in before_events)
    initial_budget=request[0]['payload'].get('budget_report') if request else None
    final_budget=request[-1]['payload'].get('budget_report') if request else None
    checks={
        'immutable_source_Git_bytes_task_registered_model_tool_and_config':True,
        'fully_verified_durable_original_and_resumed_source_hash_chain':True,
        'two_distinct_registered_model_leases_and_separate_processes':start['first_lease_id']!=second['resume_lease_id']
            and start['pid']!=second['pid'] and first['status']=='cancelled_after_verified_tool_result_pre_final'
            and resume['status']=='final_response_committed_pending_independent_verifier',
        'original_pre_final_cancellation_was_durable_and_no_final_model_sent':
            original_count['model_request_sent']==original_count['model_response_received']==1
            and original_count['tool_called']==original_count['tool_result']==1
            and first.get('latest_event_type')=='tool_result'
            and first.get('last_event_hash')==tool[0]['hash'] if tool else False,
        'cancelled_first_process_source_receipt_matches_original_first_phase':
            dict(original_count)==first.get('source_event_counts')
            and first.get('source_events')==len(before_events)
            and first.get('cancel_callback_armed') is True
            and first.get('final_provider_model_request_sent') is False,
        'first_original_model_advertised_only_exact_registered_calculator':
            original_request.get('model')==MODEL
            and [m.get('role') for m in original_request.get('messages',[])]==['system','user']
            and original_request.get('messages',[{},{}])[1].get('content')==TASK
            and original_request.get('tool_choice')=='required'
            and len(original_request.get('tools',[]))==1
            and original_request['tools'][0].get('function',{}).get('name')=='calculator'
            and original_request['tools'][0].get('function',{}).get('parameters')==CalculatorTool.input_schema,
        'original_provider_issued_actual_native_function_ID_and_arguments':bool(parsed)
            and parsed.function_name=='calculator'
            and _equivalent_exact_expression(parsed.arguments.get('expression'))
            and original_response.get('native_tool_action_accepted') is True
            and original_response.get('model_http_request_sent') is True,
        'exactly_one_genuine_registered_calculator_execution_and_output':len(called)==len(tool)==1
            and called[0]['payload'].get('tool_name')=='calculator'
            and _equivalent_exact_expression(called[0]['payload'].get('tool_input',{}).get('expression'))
            and isinstance(output,dict) and output.get('result')==EXPECTED_RESULT
            and tool[0]['payload'].get('provider_call_id')==parsed.provider_call_id if parsed and tool else False,
        'real_final_request_has_original_provider_assistant_and_tool_identity':
            len(request)==2 and len({r['payload'].get('call_id') for r in request})==2
            and [m.get('role') for m in final_request.get('messages',[])]==['system','user','assistant','tool']
            and final_request.get('messages',[])[0:2]==original_request.get('messages',[])
            and len(final_request['messages'][2].get('tool_calls',[]))==1
            and bool(parsed)
            and final_request['messages'][2]['tool_calls'][0].get('id')==parsed.provider_call_id
            and final_request['messages'][3].get('tool_call_id')==parsed.provider_call_id
            and json.loads(final_request['messages'][3]['content']).get('result')==EXPECTED_RESULT,
        'exact_model_free_native_input_output_budget_for_each_source_post':all(
            isinstance(r,dict) and type(r.get('exact_native_input_tokens')) is int
            and r['exact_native_input_tokens']>0
            and r.get('model_free_source_confirmation') is True
            and r.get('required_tokens',0)<=r.get('context_limit',-1)
            for r in (initial_budget,final_budget)),
        'real_final_provider_stream_completed_with_supported_answer':
            len(response)==2 and final_response.get('native_final_stream_done') is True
            and final_response.get('completion',{}).get('finish_reason')=='stop'
            and isinstance(answer,str) and str(EXPECTED_RESULT) in answer
            and final_response.get('native_final_request_event_hash')==request[-1]['hash']
            and final_response.get('native_original_result_event_hash')==tool[0]['hash'] if tool and request else False,
        'single_durable_user_final_assistant_turn_from_same_original_source':
            c['turn_started']==c['turn_finished']==1 and len(users)==len(assistants)==1
            and users[0]['payload']['message'].get('content')==TASK
            and users[0]['payload']['message'].get('metadata',{}).get('source')=='native_broker_original_user'
            and assistants[0]['payload']['message'].get('content')==answer
            and assistants[0]['payload']['message'].get('metadata',{}).get('source')=='native_broker_verified_final_answer'
            and rows[-1]['type']=='turn_finished' if users and assistants else False,
        'no_original_or_resumed_model_retry_no_duplicate_tool_or_side_effect':
            c['model_request_sent']==c['model_response_received']==2
            and c['tool_called']==c['tool_result']==1
            and c['tool_error']==c['model_call_failed']==c['model_retry_scheduled']==0,
        'distinct_final_resume_receipt_matches_committed_original_event':
            resume.get('first_last_event_hash')==tool[0]['hash']
            and resume.get('last_event_hash')==rows[-1]['hash']
            and resume.get('source_event_counts')==dict(c)
            and type(resume.get('elapsed_seconds')) in (int,float)
            and 0<resume['elapsed_seconds']<1200 if tool else False,
    }
    return {'status':'verified_first_pass' if all(checks.values()) else 'failed_or_unverified',
            'checks':checks,'passed':sum(bool(x) for x in checks.values()),'total':len(checks),
            'source_revision':manifest['source_revision'],'model':MODEL,'native_function':'calculator',
            'source_journal_sha256':sha(original),
            'original_first_broker_lease_id_sha256':sha(start['first_lease_id'].encode()),
            'independent_resumed_broker_lease_id_sha256':sha(second['resume_lease_id'].encode()),
            'original_provider_call_id_sha256':sha(parsed.provider_call_id.encode()) if parsed else None,
            'model_request_count':len(request),'actual_tool_calls':len(called),
            'first_model_original_elapsed_seconds':first.get('elapsed_seconds'),
            'new_resumed_model_elapsed_seconds':resume.get('elapsed_seconds'),
            'provider_reported_input_tokens':[x['payload'].get('completion',{}).get('native_model_prompt_tokens_reported',x['payload'].get('completion',{}).get('prompt_tokens_reported')) for x in response],
            'original_input_roles':[[m.get('role') for m in e['payload'].get('request',{}).get('messages',[])] for e in request],
            'no_model_or_tool_executed_by_independent_verifier':True}


def main() -> int:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,required=True)
    ap.add_argument('--evidence',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    if a.out.exists():
        raise ValueError('Refuse to overwrite any prior independent original verdict')
    verdict=check(a.repo,a.evidence)
    a.out.write_text(json.dumps(verdict,indent=2,sort_keys=True)+'\n')
    print('INDEPENDENT_NATIVE_CANCEL_RECONNECT_RESULT',json.dumps({
        k:verdict[k] for k in ('status','passed','total','model_request_count','actual_tool_calls')},sort_keys=True))
    return 0 if verdict['status']=='verified_first_pass' else 3


if __name__=='__main__':raise SystemExit(main())
