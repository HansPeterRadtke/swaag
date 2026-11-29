#!/usr/bin/env python3
"""Independent original-Git/model/tool oracle for genuine TWO native AST steps.

No model request, tool execution, file modification or source history replay.
Complete original bounded event sequence, roles and provider IDs are checked.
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
from swaag.tools.builtin import PythonSourceStructureTool
from swaag.types import HistoryEvent
from scripts.demos.nov29_broker_native_two_source_oneuse import (
    SCHEMA,SESSION,MODEL,FIRST,SECOND,SOURCES,TWO_SOURCES,sha,original_user_request,
)


def _source_calls(response) -> tuple:
    fragments=response.payload.get('provider_native_tool_fragments')
    if not isinstance(fragments,list) or not 1<=len(fragments)<=4096:
        raise ValueError('Real original native provider fragments missing')
    source=NativeToolCallAccumulator(max_calls=1,max_chunks=4096)
    for f in fragments:
        if not isinstance(f,dict):
            raise ValueError('Native original provider fragment invalid')
        source.add({'choices':[{'index':0,'delta':{'tool_calls':[f]}}]})
    calls=source.finish()
    if len(calls)!=1:return ()
    return calls


def check(repo: Path,folder: Path) -> dict:
    if (not repo.is_absolute() or not repo.is_dir() or repo.is_symlink()
            or not folder.is_absolute() or not folder.is_dir() or folder.is_symlink()):
        raise ValueError('Original source and evidence directories must be real absolute paths')
    m=json.loads((folder/'manifest.json').read_text())
    expected_user=original_user_request(repo)
    if (m.get('schema')!=SCHEMA or m.get('source_repo')!=str(repo)
            or m.get('model')!=MODEL
            or m.get('first_source')!=str(repo/FIRST)
            or m.get('second_source')!=str(repo/SECOND)
            or m.get('native_tool')!='python_source_structure'
            or m.get('tool_schema_sha256')!=sha(json.dumps(PythonSourceStructureTool.input_schema,sort_keys=True).encode())
            or m.get('task_sha256')!=sha((folder/'task.txt').read_bytes())
            or (folder/'task.txt').read_text()!=expected_user
            or m.get('config_sha256')!=sha((folder/'config.toml').read_bytes())
            or m.get('stateful_read_only_only') is not True
            or m.get('side_effects_allowed') is not False
            or not isinstance(m.get('source_sha256'),dict)
            or set(m['source_sha256'])!=set(SOURCES)):
        raise ValueError('Frozen source/user/native function/permission manifest invalid')
    oracle={}
    for path in SOURCES:
        blob=subprocess.check_output(['git','-C',str(repo),'show',m['source_revision']+':'+path],timeout=15)
        if m['source_sha256'][path]!=sha(blob):
            raise ValueError('Original Git file blob differs from exact source manifest')
        if path in TWO_SOURCES:
            tests=[n.name for n in ast.parse(blob,filename=path).body
                   if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name.startswith('test_')]
            if not tests:raise ValueError('Original AST file no longer has top-level declarations')
            oracle[path]={'test_count':len(tests),'first_test':tests[0],'source_sha256':sha(blob)}
    if m.get('oracle')!=oracle or m.get('expected_combined_count')!=sum(x['test_count'] for x in oracle.values()):
        raise ValueError('Original AST oracle facts do not match unmodified Git source')
    marker=json.loads((folder/'.original_one_use_started.json').read_text())
    report=json.loads((folder/'result.json').read_text())
    if (marker.get('source_revision')!=m['source_revision']
            or marker.get('source_manifest_sha256')!=sha((folder/'manifest.json').read_bytes())
            or marker.get('owner')!='owner-20261128-swaag-core'
            or marker.get('model_alias')!=MODEL
            or not isinstance(marker.get('lease_id'),str)
            or not marker['lease_id'].startswith('rb_')
            or marker.get('never_replay_original_model_or_tool_effect') is not True
            or marker.get('lease_id')!=report.get('lease_id')
            or report.get('source_revision')!=m['source_revision']):
        raise ValueError('Original single-use broker/model/source identity inconsistent')
    histories=list((folder/'sessions').glob('*/complete_history.jsonl'))
    if (len(histories)!=1 or histories[0].is_symlink()
            or not histories[0].is_file() or histories[0].stat().st_size>60_000_000):
        raise ValueError('Exactly one bounded original SWAAG durable session required')
    original_data=histories[0].read_bytes()
    rows=[HistoryEvent(**json.loads(line)) for line in original_data.decode().splitlines() if line.strip()]
    if not 12<=len(rows)<=4096:
        raise ValueError('Native original two-step source journal missing or excessive')
    previous=None
    for index,event in enumerate(rows):
        if event.session_id!=SESSION or event.sequence!=index+1:
            raise ValueError('Two-step original session contains mixed or reordered source events')
        verify_event_integrity(event,previous)
        previous=event.hash
    counts=Counter(e.event_type for e in rows)
    requests=[e for e in rows if e.event_type=='model_request_sent']
    responses=[e for e in rows if e.event_type=='model_response_received']
    invoked=[e for e in rows if e.event_type=='tool_called']
    output=[e for e in rows if e.event_type=='tool_result']
    users=[e for e in rows if e.event_type=='message_added' and e.payload.get('message',{}).get('role')=='user']
    assistants=[e for e in rows if e.event_type=='message_added' and e.payload.get('message',{}).get('role')=='assistant']
    deterministic_evaluations=[e for e in rows if e.event_type=='completion_evaluated']
    native_calls=[]
    for r in responses[:2]:
        try:native_calls.append(_source_calls(r))
        except (TypeError,ValueError,RuntimeError):native_calls.append(())
    first_requests=[r.payload.get('request') for r in requests]
    role_lists=[[msg.get('role') for msg in x.get('messages',[])]
                if isinstance(x,dict) else [] for x in first_requests]
    actual_response=[r.payload.get('completion',{}) for r in responses]
    check_model_ids=(len(requests)==3 and len(responses)==3
                     and len({r.payload.get('call_id') for r in requests})==3
                     and [r.payload.get('call_id') for r in requests]==
                          [r.payload.get('call_id') for r in responses])
    ids=[calls[0].provider_call_id for calls in native_calls if len(calls)==1]
    correct_tools=len(native_calls)==2 and len(ids)==2 and len(set(ids))==2
    correct_source_results=[]
    for idx,path in enumerate(TWO_SOURCES):
        src=oracle[path]
        valid=(idx<len(output) and idx<len(invoked) and idx<len(native_calls)
               and len(native_calls[idx])==1
               and native_calls[idx][0].function_name=='python_source_structure'
               and native_calls[idx][0].arguments.get('path')==str(repo/path))
        if valid:
            current=output[idx].payload.get('output')
            valid=(isinstance(current,dict)
                   and current.get('path')==str(repo/path)
                   and current.get('source_sha256')==src['source_sha256']
                   and current.get('counts',{}).get('top_level_test_functions')==src['test_count']
                   and any(x.get('name')==src['first_test'] for x in current.get('top_level_functions',[]))
                   and invoked[idx].payload.get('provider_call_id')==ids[idx]
                   and output[idx].payload.get('provider_call_id')==ids[idx]
                   and output[idx].payload.get('provider_tool_called_event_hash')==invoked[idx].hash)
        correct_source_results.append(valid)
    final_answer=(actual_response[-1].get('text') if len(actual_response)==3 else None)
    final_roles=bool(len(first_requests)==3 and len(ids)==2 and
                     role_lists==[
                        ['system','user'],
                        ['system','user','assistant','tool'],
                        ['system','user','assistant','tool','assistant','tool'],
                     ])
    if final_roles:
        step2,final=first_requests[1:]
        final_roles=(first_requests[0]['messages'][1]['content']==expected_user
                     and step2['messages'][1]['content']==expected_user
                     and final['messages'][1]['content']==expected_user
                     and step2['messages'][2]['tool_calls'][0]['id']==ids[0]
                     and step2['messages'][3]['tool_call_id']==ids[0]
                     and final['messages'][2]['tool_calls'][0]['id']==ids[0]
                     and final['messages'][3]['tool_call_id']==ids[0]
                     and final['messages'][4]['tool_calls'][0]['id']==ids[1]
                     and final['messages'][5]['tool_call_id']==ids[1]
                     and all('tools' in x and x.get('tool_choice')=='required'
                             and len(x['tools'])==1
                             and x['tools'][0]['function']['name']=='python_source_structure'
                             and x['tools'][0]['function']['parameters']==PythonSourceStructureTool.input_schema
                             for x in first_requests[:2])
                     and 'tools' not in final and 'tool_choice' not in final)
    def unique_json_fields(pairs):
        result={}
        for k,v in pairs:
            if k in result:raise ValueError('Duplicate final JSON key')
            result[k]=v
        return result
    try:
        final_data=json.loads(final_answer,object_pairs_hook=unique_json_fields,
                              parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Nonfinite')))
    except (ValueError,TypeError,UnicodeError,RecursionError):
        final_data=None
    expected_answer={'first':{
        'count':oracle[FIRST]['test_count'],'first_test':oracle[FIRST]['first_test']},
        'second':{
        'count':oracle[SECOND]['test_count'],'first_test':oracle[SECOND]['first_test']},
        'combined_count':m['expected_combined_count']}
    final_accuracy=(type(final_data) is dict and final_data==expected_answer
                    and all(type(final_data[k]['count']) is int for k in ('first','second'))
                    and type(final_data['combined_count']) is int)
    budgets=all(isinstance(r.payload.get('budget_report'),dict)
                and type(r.payload['budget_report'].get('exact_native_input_tokens')) is int
                and r.payload['budget_report']['exact_native_input_tokens']>0
                and r.payload['budget_report'].get('model_free_source_confirmation') is True
                and r.payload['budget_report'].get('required_tokens',0)<=r.payload['budget_report'].get('context_limit',-1)
                for r in requests)
    checks={
      'verified_exact_frozen_source_user_permissions_tool_schemas_and_ast_oracle':True,
      'original_complete_immutable_single_session_event_hash_chain':True,
      'three_real_provider_requests_responses_distinct_original_source_ids':check_model_ids,
      'actual_two_provider_issued_native_function_ids_are_distinct':correct_tools,
      'two_original_advertised_native_tool_and_final_model_role_sequences':final_roles,
      'exact_three_model_free_native_input_output_context_budgets':budgets,
      'one_registered_ast_reader_per_step_no_extra_tool':len(invoked)==len(output)==2
            and all(e.payload.get('tool_name')=='python_source_structure' for e in invoked)
            and counts['tool_error']==counts['model_call_failed']==counts['model_retry_scheduled']==0,
      'first_original_git_source_ast_and_actual_read_result':correct_source_results[0],
      'second_distinct_original_git_source_ast_and_actual_read_result':correct_source_results[1],
      'two_original_permissioned_file_reads_logged_without_writes':
            counts['file_read_requested']==counts['filesystem_read']==2
            and counts['tool_error']==0,
      'real_final_native_model_answer_complete_and_matches_both_sources':
            len(responses)==3 and responses[-1].payload.get('native_final_stream_done') is True
            and actual_response[-1].get('finish_reason')=='stop' and final_accuracy,
      'only_one_durable_original_user_and_verified_assistant_turn':len(users)==len(assistants)==1
            and len(deterministic_evaluations)==1
            and deterministic_evaluations[0].payload.get('complete') is True
            and deterministic_evaluations[0].payload.get('source_model_response_event_hash')==responses[-1].hash
            and deterministic_evaluations[0].payload.get('source_tool_result_hashes')==[x.hash for x in output]
            and deterministic_evaluations[0].payload.get('source_combined_test_count')==m['expected_combined_count']
            and deterministic_evaluations[0].payload.get('no_automatic_model_retry') is True
            and users[0].payload.get('message',{}).get('content')==expected_user
            and users[0].payload['message'].get('metadata',{}).get('source')=='native_broker_original_user'
            and assistants[0].payload.get('message',{}).get('content')==final_answer
            and assistants[0].payload['message'].get('metadata',{}).get('source')=='native_broker_verified_two_source_final_answer'
            and counts['turn_started']==counts['turn_finished']==1
            and rows[-1].event_type=='turn_finished' and rows[-1].payload.get('tool_steps')==2,
      'real_original_oneuse_process_model_tool_final_receipt':report.get('status')=='real_model_complete_pending_independent_verifier'
            and report.get('two_distinct_source_tool_results') is True
            and report.get('last_original_event_hash')==rows[-1].hash
            and type(report.get('elapsed_seconds')) in (float,int)
            and 0<report['elapsed_seconds']<1200,
      'no_automatic_model_or_tool_replay_and_no_unadvertised_functions':
            counts['model_request_sent']==counts['model_response_received']==3
            and counts['tool_called']==counts['tool_result']==2
            and counts['model_retry_scheduled']==counts['model_call_failed']==counts['tool_error']==0,
    }
    return {'status':'verified_first_pass' if all(checks.values()) else 'failed_or_unverified',
            'checks':checks,'passed':sum(bool(v) for v in checks.values()),'total':len(checks),
            'source_revision':m['source_revision'],'model_alias':MODEL,
            'source_file_oracles':oracle,'model_request_count':len(requests),
            'model_response_count':len(responses),'actual_registered_tool_calls':len(invoked),
            'original_native_function_id_sha256':[sha(x.encode()) for x in ids],
            'source_journal_sha256':sha(original_data),
            'original_source_events':len(rows),
            'model_input_roles':role_lists,
            'original_exact_preflight_tokens':[x.payload.get('budget_report',{}).get('exact_native_input_tokens') for x in requests],
            'provider_completion_token_counts':[x.get('native_model_output_tokens_reported',x.get('completion_tokens_reported')) for x in actual_response],
            'original_elapsed_seconds':report.get('elapsed_seconds'),
            'no_model_or_tool_executed_by_verifier':True}


def main() -> int:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,required=True)
    ap.add_argument('--evidence',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    if a.out.exists():raise ValueError('Original independent verdict may not be overwritten')
    verdict=check(a.repo,a.evidence)
    a.out.write_text(json.dumps(verdict,indent=2,sort_keys=True)+'\n')
    print('INDEPENDENT_NATIVE_TWO_STEP_ORIGINAL_VERDICT',json.dumps({
        k:verdict[k] for k in ('status','passed','total','model_request_count','actual_registered_tool_calls')}))
    return 0 if verdict['status']=='verified_first_pass' else 3


if __name__=='__main__':raise SystemExit(main())
