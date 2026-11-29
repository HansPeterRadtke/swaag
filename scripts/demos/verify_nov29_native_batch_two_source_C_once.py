#!/usr/bin/env python3
"""Independent, read-only original Git/provider source validator for batch C.

No model POST, original tool re-execution, editing an original evidence file,
network or replacement of a failed one-use result. The checks are source
facts from actual original Git bytes, provider native ID and durable session.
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
from scripts.demos.nov29_native_batch_two_source_C_once import (
    SCHEMA,SESSION,MODEL,FIRST,SECOND,FILES,SOURCES,sha,task,
)


def _no_duplicate_json_keys(pairs):
    d={}
    for key,value in pairs:
        if key in d:raise ValueError('Duplicate original model JSON answer field')
        d[key]=value
    return d


def check(repo:Path,folder:Path,*,allow_distinct_final_resume_lease:bool=False)->dict:
    if (not repo.is_absolute() or not repo.is_dir() or repo.is_symlink()
            or not folder.is_absolute() or not folder.is_dir() or folder.is_symlink()):
        raise ValueError('Original source and history roots must be real absolute paths')
    m=json.loads((folder/'manifest.json').read_text())
    if (m.get('schema')!=SCHEMA or m.get('source_repo')!=str(repo)
            or m.get('model')!=MODEL
            or m.get('first_source')!=str(repo/FIRST)
            or m.get('second_source')!=str(repo/SECOND)
            or m.get('native_tool')!='python_source_structure'
            or m.get('native_tool_schema_sha256')!=sha(json.dumps(PythonSourceStructureTool.input_schema,sort_keys=True).encode())
            or m.get('original_user_sha256')!=sha((folder/'task.txt').read_bytes())
            or (folder/'task.txt').read_text()!=task(repo)
            or m.get('config_sha256')!=sha((folder/'config.toml').read_bytes())
            or m.get('one_provider_response_must_have_exactly_two_distinct_native_calls') is not True
            or m.get('stateful_read_only_only') is not True
            or m.get('side_effects_allowed') is not False
            or not isinstance(m.get('source_sha256'),dict)
            or set(m['source_sha256'])!=set(SOURCES)):
        raise ValueError('Original fixed batch Git/model/user/authority manifest not valid')
    oracle={}
    for name in SOURCES:
        source=subprocess.check_output(['git','-C',str(repo),'show',m['source_revision']+':'+name],timeout=14)
        if sha(source)!=m['source_sha256'][name]:
            raise ValueError('Original Git source bytes differ from immutable manifest')
        if name in FILES:
            tests=[n.name for n in ast.parse(source,filename=name).body
                   if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name.startswith('test_')]
            if not tests:raise ValueError('Original file lacks declared top-level tests')
            oracle[name]={'source_sha256':sha(source),'test_count':len(tests),'first_test':tests[0]}
    if m.get('oracle')!=oracle or m.get('expected_total_count')!=sum(o['test_count'] for o in oracle.values()):
        raise ValueError('Original test declaration AST oracle does not match Git blobs')
    marker=json.loads((folder/'.original_one_use_started.json').read_text())
    result=json.loads((folder/'result.json').read_text())
    if (marker.get('source_revision')!=m['source_revision']
            or marker.get('source_manifest_sha256')!=sha((folder/'manifest.json').read_bytes())
            or marker.get('owner')!='owner-20261128-swaag-core'
            or marker.get('model_alias')!=MODEL
            or marker.get('new_original_oneuse_before_provider_POST') is not True
            or not isinstance(marker.get('lease_id'),str) or not marker['lease_id'].startswith('rb_')
            or (marker.get('lease_id')!=result.get('lease_id')
                and allow_distinct_final_resume_lease is not True)
            or result.get('source_revision')!=m['source_revision']):
        raise ValueError('Original one-use batch model/lease/manifest identity invalid')
    histories=list((folder/'sessions').glob('*/complete_history.jsonl'))
    if (len(histories)!=1 or histories[0].is_symlink() or not histories[0].is_file()
            or histories[0].stat().st_size>60_000_000):
        raise ValueError('Exactly one bounded original SWAAG batch source journal required')
    b=histories[0].read_bytes()
    rows=[HistoryEvent(**json.loads(line)) for line in b.decode().splitlines() if line.strip()]
    if not 12<=len(rows)<=4096:
        raise ValueError('Original accepted native batch source events absent/excessive')
    previous=None
    for index,e in enumerate(rows):
        if e.session_id!=SESSION or e.sequence!=index+1:
            raise ValueError('Native batch original mixed or reordered session source')
        verify_event_integrity(e,previous);previous=e.hash
    counts=Counter(x.event_type for x in rows)
    requests=[x for x in rows if x.event_type=='model_request_sent']
    responses=[x for x in rows if x.event_type=='model_response_received']
    invoked=[x for x in rows if x.event_type=='tool_called']
    tools=[x for x in rows if x.event_type=='tool_result']
    users=[x for x in rows if x.event_type=='message_added' and x.payload.get('message',{}).get('role')=='user']
    assistants=[x for x in rows if x.event_type=='message_added' and x.payload.get('message',{}).get('role')=='assistant']
    evals=[x for x in rows if x.event_type=='completion_evaluated']
    first_request=requests[0].payload.get('request') if requests else {}
    final_request=requests[-1].payload.get('request') if requests else {}
    role_lists=[[t.get('role') for t in req.get('messages',[])] for req in (first_request,final_request)
                if isinstance(req,dict)]
    native_calls=()
    if responses:
        frags=responses[0].payload.get('provider_native_tool_fragments')
        if isinstance(frags,list) and 1<=len(frags)<=4096:
            try:
                parser=NativeToolCallAccumulator(max_calls=2,max_chunks=4096)
                for f in frags:
                    parser.add({'choices':[{'index':0,'delta':{'tool_calls':[f]}}]})
                native_calls=parser.finish()
            except (ValueError,TypeError,RuntimeError):pass
    source_identities=(len(native_calls)==2 and native_calls[0].provider_call_id!=native_calls[1].provider_call_id
                       and tuple(c.function_name for c in native_calls)==('python_source_structure','python_source_structure')
                       and tuple(c.arguments.get('path') for c in native_calls)==(str(repo/FIRST),str(repo/SECOND)))
    # Independently verify original permissioned FILE READ events, not merely
    # the tool's reported source hash/count. The original raw text must be
    # byte-equal to the exact pinned Git blob and precede the linked result.
    original_read_requests=[e for e in rows if e.event_type=='file_read_requested']
    original_reads=[e for e in rows if e.event_type=='filesystem_read']
    read_fidelity=[]
    for idx,name in enumerate(FILES):
        valid=(idx<len(original_read_requests) and idx<len(original_reads)
               and idx<len(invoked) and idx<len(tools))
        if valid:
            asked=original_read_requests[idx]
            actual=original_reads[idx]
            read=actual.payload
            text=read.get('text')
            valid=(asked.payload.get('path')==str(repo/name)
                   and asked.payload.get('reason')=='python_source_structure'
                   and read.get('path')==str(repo/name)
                   and read.get('relative_path')==name
                   and isinstance(text,str)
                   and read.get('size_chars')==len(text)
                   and sha(text.encode('utf-8'))==oracle[name]['source_sha256']
                   and invoked[idx].sequence < asked.sequence < actual.sequence < tools[idx].sequence)
        read_fidelity.append(valid)
    output_facts=[]
    for idx,name in enumerate(FILES):
        o=oracle[name]
        valid=source_identities and len(tools)>idx and len(invoked)>idx
        if valid:
            original=tools[idx].payload.get('output')
            valid=(isinstance(original,dict) and original.get('path')==str(repo/name)
                   and original.get('source_sha256')==o['source_sha256']
                   and original.get('counts',{}).get('top_level_test_functions')==o['test_count']
                   and any(t.get('name')==o['first_test'] for t in original.get('top_level_functions',[]))
                   and invoked[idx].payload.get('provider_call_id')==native_calls[idx].provider_call_id
                   and tools[idx].payload.get('provider_call_id')==native_calls[idx].provider_call_id
                   and tools[idx].payload.get('provider_tool_called_event_hash')==invoked[idx].hash
                   and tools[idx].payload.get('provider_response_event_hash')==responses[0].hash)
        output_facts.append(valid)
    model_text=responses[-1].payload.get('completion',{}).get('text') if len(responses)==2 else None
    try:
        final_data=json.loads(model_text,object_pairs_hook=_no_duplicate_json_keys,
            parse_constant=lambda value:(_ for _ in ()).throw(ValueError('Nonfinite value')))
    except (ValueError,TypeError,UnicodeError,RecursionError):final_data=None
    expected_final={'first':{'count':oracle[FIRST]['test_count'],'first_test':oracle[FIRST]['first_test']},
                    'second':{'count':oracle[SECOND]['test_count'],'first_test':oracle[SECOND]['first_test']},
                    'combined_count':m['expected_total_count']}
    final_accurate=(type(final_data) is dict and final_data==expected_final
                    and all(type(final_data[x]['count']) is int for x in ('first','second'))
                    and type(final_data['combined_count']) is int)
    role_ok=(len(requests)==len(responses)==2
             and role_lists==[['system','user'],['system','user','assistant','tool','tool']]
             and len({r.payload.get('call_id') for r in requests})==2
             and [r.payload.get('call_id') for r in requests]==[r.payload.get('call_id') for r in responses]
             and len(native_calls)==2)
    if role_ok:
        final_roles=final_request['messages']
        role_ok=(first_request['messages'][1]['content']==task(repo)
                 and final_roles[1]['content']==task(repo)
                 and 'tools' in first_request and first_request.get('tool_choice')=='required'
                 and len(first_request['tools'])==1
                 and first_request['tools'][0].get('function',{}).get('name')=='python_source_structure'
                 and first_request['tools'][0]['function'].get('parameters')==PythonSourceStructureTool.input_schema
                 and 'tools' not in final_request and 'tool_choice' not in final_request
                 and [c.get('id') for c in final_roles[2]['tool_calls']]==[c.provider_call_id for c in native_calls]
                 and [c.get('tool_call_id') for c in final_roles[3:]]==[c.provider_call_id for c in native_calls]
                 and [json.loads(c['content']) for c in final_roles[3:]]==[
                     t.payload.get('output') for t in tools])
    accepted_first=(responses and responses[0].payload.get('native_tool_action_accepted') is True
                    and responses[0].payload.get('model_http_request_sent') is True
                    and responses[0].payload.get('provider_native_tool_calls')==[
                        c.bounded_metadata() for c in native_calls]
                    and responses[0].payload.get('native_provider_request_event_hash')==requests[0].hash)
    correct_budgets=all(isinstance(e.payload.get('budget_report'),dict)
                        and e.payload['budget_report'].get('model_free_source_confirmation') is True
                        and type(e.payload['budget_report'].get('exact_native_input_tokens')) is int
                        and e.payload['budget_report']['exact_native_input_tokens']>0
                        and e.payload['budget_report'].get('required_tokens',0)<=e.payload['budget_report'].get('context_limit',-1)
                        for e in requests)
    finished=(len(responses)==2 and responses[1].payload.get('native_final_stream_done') is True
              and responses[1].payload.get('completion',{}).get('finish_reason')=='stop'
              and responses[1].payload.get('native_final_request_event_hash')==requests[1].hash
              and responses[1].payload.get('source_tool_result_hashes')==[x.hash for x in tools])
    evaluation=(len(evals)==1 and evals[0].payload.get('complete') is True
                and evals[0].payload.get('source_model_response_event_hash')==responses[-1].hash
                and evals[0].payload.get('source_tool_result_hashes')==[x.hash for x in tools]
                and evals[0].payload.get('source_combined_test_count')==m['expected_total_count']
                and evals[0].payload.get('no_automatic_retry') is True)
    checks={
      'original_git_file_blobs_model_user_permissions_and_AST_oracle':True,
      'original_one_use_live_broker_owner_revision_bound_to_single_session':True,
      'original_event_chain_hashes_and_single_source_session_verified':True,
      'two_distinct_real_model_requests_responses_only':len(requests)==len(responses)==2
           and len({r.payload.get('call_id') for r in requests})==2,
      'single_provider_response_contains_exact_two_distinct_original_native_ids_and_paths':source_identities,
      'model_request_advertised_exact_registered_AST_and_final_roles':role_ok,
      'all_original_model_source_input_budgets_exact_and_bounded':correct_budgets,
      'actual_model_first_native_batch_source_id_and_accepted_stream':bool(accepted_first),
      'first_registered_real_AST_file_result_matches_original_Git':output_facts[0],
      'second_registered_real_AST_file_result_matches_original_Git':output_facts[1],
      'two_real_permissioned_file_read_source_event_pairs_no_unauthorized_tool':
           counts['file_read_requested']==counts['filesystem_read']==2
           and all(read_fidelity)
           and counts['tool_called']==counts['tool_result']==2
           and counts['tool_error']==counts['model_call_failed']==counts['model_retry_scheduled']==0,
      'real_native_final_stream_complete_and_source_accurate_strict_JSON':finished and final_accurate,
      'deterministic_source_result_completion_evaluator_accepted_with_no_retry':evaluation,
      'one_original_user_and_accepted_final_turn_with_full_immutable_receipt':
           len(users)==len(assistants)==1 and users[0].payload.get('message',{}).get('content')==task(repo)
           and users[0].payload['message'].get('metadata',{}).get('source')=='native_broker_original_user'
           and assistants[0].payload['message'].get('content')==model_text
           and assistants[0].payload['message'].get('metadata',{}).get('source')=='native_broker_verified_two_source_batch_final_answer'
           and counts['turn_started']==counts['turn_finished']==1
           and rows[-1].event_type=='turn_finished'
           and rows[-1].payload.get('tool_steps')==2
           and result.get('status')=='real_model_complete_pending_independent_verification'
           and result.get('source_last_event_hash')==rows[-1].hash
           and 0<result.get('elapsed_seconds',0)<1200,
    }
    return {'status':'verified_first_pass' if all(checks.values()) else 'failed_or_unverified',
      'checks':checks,'passed':sum(bool(v) for v in checks.values()),'total':len(checks),
      'original_source_revision':m['source_revision'],'model_alias':MODEL,
      'original_source_oracles':oracle,'model_request_count':len(requests),
      'actual_registered_native_tool_calls':len(invoked),
      'actual_original_model_generated_function_id_sha256':[sha(c.provider_call_id.encode()) for c in native_calls],
      'original_history_sha256':sha(b),'original_event_count':len(rows),
      'original_request_roles':[[m.get('role') for m in x.payload.get('request',{}).get('messages',[])] for x in requests],
      'exact_model_preflight_input_tokens':[x.payload.get('budget_report',{}).get('exact_native_input_tokens') for x in requests],
      'provider_completion_tokens':[x.payload.get('completion',{}).get('native_model_output_tokens_reported',
                x.payload.get('completion',{}).get('completion_tokens_reported')) for x in responses],
      'original_elapsed_seconds':result.get('elapsed_seconds'),
      'no_model_requests_or_tools_executed_by_this_verifier':True}


def main()->int:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,required=True)
    ap.add_argument('--evidence',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    if a.out.exists():raise ValueError('Refuse overwrite of prior independent original verifier')
    v=check(a.repo,a.evidence)
    a.out.write_text(json.dumps(v,indent=2,sort_keys=True)+'\n')
    print('INDEPENDENT_ORIGINAL_NATIVE_BATCH_C',json.dumps({k:v[k] for k in
         ('status','passed','total','model_request_count','actual_registered_native_tool_calls')},sort_keys=True))
    return 0 if v['status']=='verified_first_pass' else 3

if __name__=='__main__':raise SystemExit(main())
