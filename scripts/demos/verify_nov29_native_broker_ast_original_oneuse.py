#!/usr/bin/env python3
"""Independently verify original private Qwen provider-native AST file evidence."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import subprocess

from swaag.events import verify_event_integrity
from swaag.types import HistoryEvent
from swaag.native_tool_protocol import NativeToolCallAccumulator
from swaag.tools.builtin import PythonSourceStructureTool
from scripts.demos.nov29_native_broker_ast_original_oneuse import (
    SCHEMA,TARGET,ORIGINAL_SOURCES,MODEL,URL,sha,
)


def check(repo: Path,folder: Path) -> dict:
    if (not repo.is_absolute() or not repo.is_dir() or repo.is_symlink()
            or not folder.is_absolute() or not folder.is_dir() or folder.is_symlink()):
        raise ValueError('Frozen original native AST source evidence root missing')
    manifest=json.loads((folder/'manifest.json').read_text())
    if (manifest.get('schema')!=SCHEMA or manifest.get('source_repo')!=str(repo)
            or manifest.get('model')!=MODEL or manifest.get('base_url')!=URL
            or manifest.get('tool_name')!='python_source_structure'
            or manifest.get('tool_schema_sha256')!=sha(json.dumps(PythonSourceStructureTool.input_schema,sort_keys=True).encode())
            or manifest.get('task_sha256')!=sha((folder/'task.txt').read_bytes())
            or manifest.get('config_sha256')!=sha((folder/'config.toml').read_bytes())
            or manifest.get('side_effect_tools_allowed') is not False
            or manifest.get('read_roots')!=[str(repo)]):
        raise ValueError('Original native AST permissions/model/user source manifest invalid')
    for name in ORIGINAL_SOURCES:
        source=subprocess.check_output(['git','-C',str(repo),'show',manifest['source_revision']+':'+name],timeout=12)
        if sha(source)!=manifest['source_sha256'][name]:
            raise ValueError('Native AST original source Git blob mismatch')
    original=subprocess.check_output(['git','-C',str(repo),'show',manifest['source_revision']+':'+TARGET],timeout=12)
    functions=[node.name for node in ast.parse(original).body
               if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and node.name.startswith('test_')]
    expected_count=len(functions);first=functions[0]
    if (manifest['oracle']['target']!=TARGET or
            manifest['oracle']['test_count']!=expected_count or
            manifest['oracle']['first_test_name']!=first):
        raise ValueError('Original Python AST oracle count/name does not match Git blob')
    receipt=json.loads((folder/'result.json').read_text())
    marker=json.loads((folder/'.one_use_started.json').read_text())
    if (marker.get('source_revision')!=manifest['source_revision']
            or receipt.get('source_revision')!=manifest['source_revision']
            or marker.get('owner')!='owner-20261128-swaag-core'
            or marker.get('no_replay') is not True
            or marker.get('lease_id')!=receipt.get('lease_id')):
        raise ValueError('Source-bound one-use broker original identity missing')
    files=list((folder/'sessions').glob('*/complete_history.jsonl'))
    if len(files)!=1 or files[0].is_symlink() or files[0].stat().st_size>60_000_000:
        raise ValueError('Expected exactly one private bounded native AST source journal')
    source_bytes=files[0].read_bytes()
    rows=[json.loads(l) for l in source_bytes.decode().splitlines() if l.strip()]
    if not 4<=len(rows)<=4096:
        raise ValueError('Original native AST journal missing or excessive')
    previous=None
    for index,row in enumerate(rows):
        item=HistoryEvent(**row)
        if row.get('sequence')!=index+1 or row.get('session_id')!=receipt.get('session_id','brokered-native-ast-source-new-once-20261129'):
            raise ValueError('Native AST original sequence/session identity invalid')
        verify_event_integrity(item,previous);previous=item.hash
    events=Counter(r['type'] for r in rows)
    requests=[r for r in rows if r['type']=='model_request_sent']
    responses=[r for r in rows if r['type']=='model_response_received']
    calls=[r for r in rows if r['type']=='tool_called']
    results=[r for r in rows if r['type']=='tool_result']
    user=[r for r in rows if r['type']=='message_added' and r['payload'].get('message',{}).get('role')=='user']
    answers=[r for r in rows if r['type']=='message_added' and r['payload'].get('message',{}).get('role')=='assistant']
    native=None
    if len(responses)>=1:
        fragments=responses[0]['payload'].get('provider_native_tool_fragments')
        if isinstance(fragments,list) and 1<=len(fragments)<=4096:
            try:
                parser=NativeToolCallAccumulator(max_calls=1,max_chunks=4096)
                for fragment in fragments:
                    parser.add({'choices':[{'index':0,'delta':{'tool_calls':[fragment]}}]})
                parsed=parser.finish()
                if len(parsed)==1:native=parsed[0]
            except (TypeError,ValueError,RuntimeError):pass
    first_request=requests[0]['payload'].get('request') if requests else None
    final_request=requests[-1]['payload'].get('request') if requests else None
    result=results[0]['payload'].get('output') if results else None
    completion=responses[-1]['payload'].get('completion',{}) if responses else {}
    provider_path=native.arguments.get('path') if native else None
    first_model_count=(requests[0]['payload'].get('budget_report') if requests else None)
    final_model_count=(requests[-1]['payload'].get('budget_report') if requests else None)
    checks={
        'source_frozen_original_repo_and_AST_oracle_verified':True,
        'original_durable_event_hash_chain_verified':True,
        'single_original_user_instruction':len(user)==1 and user[0]['payload']['message'].get('content')==(folder/'task.txt').read_text()
            and user[0]['payload']['message'].get('metadata',{}).get('source')=='native_broker_original_user',
        'exact_first_party_native_model_requests_and_responses':len(requests)==len(responses)==2
            and len({r['payload'].get('call_id') for r in requests})==2
            and [r['payload'].get('call_id') for r in requests]==[r['payload'].get('call_id') for r in responses],
        'real_advertised_native_source_reader_schema_and_role':bool(first_request
            and first_request.get('model')==MODEL and first_request.get('tool_choice')=='required'
            and [m.get('role') for m in first_request.get('messages',[])]==['system','user']
            and len(first_request.get('tools',[]))==1
            and first_request['tools'][0].get('function',{}).get('name')=='python_source_structure'
            and first_request['tools'][0].get('function',{}).get('parameters')==PythonSourceStructureTool.input_schema),
        'exact_first_and_final_native_model_context_budgets':all(isinstance(b,dict)
            and type(b.get('exact_native_input_tokens')) is int and b['exact_native_input_tokens']>0
            and b.get('model_free_source_confirmation') is True
            and b.get('required_tokens',0)<=b.get('context_limit',-1)
            for b in (first_model_count,final_model_count)),
        'original_provider_issued_native_source_tool_identity':bool(native and native.function_name=='python_source_structure'
            and isinstance(provider_path,str) and provider_path in (TARGET,str(repo/TARGET))
            and responses[0]['payload'].get('native_tool_action_accepted') is True
            and responses[0]['payload'].get('model_http_request_sent') is True),
        'real_single_registered_source_inspection_exact_original_count_and_hash':len(calls)==len(results)==1
            and calls[0]['payload'].get('tool_name')=='python_source_structure'
            and isinstance(result,dict) and result.get('relative_path')==TARGET
            and result.get('source_sha256')==sha(original)
            and result.get('counts',{}).get('top_level_test_functions')==expected_count
            and any(f.get('name')==first for f in result.get('top_level_functions',[])),
        'real_scoped_source_file_read_evidence':events['file_read_requested']>=1
            and events['filesystem_read']>=1 and events['tool_error']==0,
        'provider_function_id_matches_real_tool_and_native_final_messages':bool(native
            and len(results)==len(calls)==1
            and results[0]['payload'].get('provider_call_id')==native.provider_call_id
            and final_request and [m.get('role') for m in final_request.get('messages',[])]==['system','user','assistant','tool']
            and final_request['messages'][2]['tool_calls'][0].get('id')==native.provider_call_id
            and final_request['messages'][3].get('tool_call_id')==native.provider_call_id),
        'accepted_final_stream_and_exact_supported_answer':len(responses)==2
            and responses[-1]['payload'].get('native_final_stream_done') is True
            and completion.get('finish_reason')=='stop'
            and isinstance(completion.get('text'),str)
            and str(expected_count) in completion['text'] and first in completion['text'],
        'durable_completed_user_assistant_turn':events['turn_started']==events['turn_finished']==1
            and len(answers)==1 and answers[0]['payload']['message'].get('content')==completion.get('text')
            and answers[0]['payload']['message'].get('metadata',{}).get('source')=='native_broker_verified_final_answer'
            and rows[-1]['type']=='turn_finished',
        'no_retries_unauthorized_tools_or_model_effect_failure':events['model_retry_scheduled']==0
            and events['tool_called']==1 and events['tool_result']==1 and events['tool_error']==events['model_call_failed']==0,
        'real_original_process_receipt_source_links_valid':receipt.get('status')=='model_complete_pending_independent_verifier'
            and receipt.get('last_event_hash')==rows[-1]['hash']
            and type(receipt.get('elapsed_seconds')) in (int,float) and 0<receipt['elapsed_seconds']<1200,
    }
    return {'status':'verified_first_pass' if all(checks.values()) else 'failed_or_unverified',
        'checks':checks,'passed':sum(checks.values()),'total':len(checks),
        'source_revision':manifest['source_revision'],'model':MODEL,
        'source_target':TARGET,'expected_test_count':expected_count,'expected_first_test':first,
        'model_request_count':len(requests),
        'provider_call_id_sha256':sha(native.provider_call_id.encode()) if native else None,
        'original_journal_sha256':sha(source_bytes),
        'input_roles':[[m.get('role') for m in r['payload'].get('request',{}).get('messages',[])] for r in requests],
        'elapsed_seconds':receipt.get('elapsed_seconds'),
        'no_model_or_tool_execution_by_verifier':True}


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,required=True)
    parser.add_argument('--evidence',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args()
    if a.out.exists():raise ValueError('Refusing overwrite of any original independent verdict')
    r=check(a.repo,a.evidence)
    a.out.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n')
    print('INDEPENDENT_QWEN_NATIVE_AST_ORIGINAL',json.dumps({k:r[k] for k in ('status','passed','total','model_request_count')}))
    return 0 if r['status']=='verified_first_pass' else 3


if __name__=='__main__':raise SystemExit(main())
