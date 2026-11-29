#!/usr/bin/env python3
"""Independent fail-closed verifier for actual broker-gated Qwen native task.

Reopen exact original source Git blobs and durable SSE/model/tool events. No
model request, tool execution, replay, publication or account action occurs.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess

from swaag.events import verify_event_integrity
from swaag.types import HistoryEvent
from swaag.native_tool_protocol import NativeToolCallAccumulator
from swaag.tools.builtin import CalculatorTool
from scripts.demos.nov29_native_broker_original_oneuse import (
    SCHEMA, TASK, URL, MODEL, SOURCE_FILES, sha,
)


def check(repo: Path,folder: Path) -> dict:
    if not repo.is_absolute() or not repo.is_dir() or not folder.is_absolute() or not folder.is_dir():
        raise ValueError('Exact private original source/evidence directories required')
    if repo.is_symlink() or folder.is_symlink():
        raise ValueError('Original source/evidence must not be symlinked')
    manifest=json.loads((folder/'manifest.json').read_text())
    if (manifest.get('schema')!=SCHEMA or manifest.get('source_repo')!=str(repo)
            or manifest.get('model')!=MODEL or manifest.get('model_base_url')!=URL
            or manifest.get('user_sha256')!=sha((folder/'task.txt').read_bytes())
            or (folder/'task.txt').read_text()!=TASK
            or manifest.get('config_sha256')!=sha((folder/'config.toml').read_bytes())
            or manifest.get('only_pure_tool_authorized') is not True
            or manifest.get('native_tool_schema_sha256')!=sha(json.dumps(CalculatorTool.input_schema,sort_keys=True).encode())):
        raise ValueError('Frozen original user/model/tool/permission manifest invalid')
    for name in SOURCE_FILES:
        blob=subprocess.check_output(['git','-C',str(repo),'show',manifest['source_revision']+':'+name],timeout=12)
        if sha(blob)!=manifest['source_sha256'][name]:
            raise ValueError('Frozen original Git source/blob hash mismatch: '+name)
    receipt=json.loads((folder/'result.json').read_text())
    marker=json.loads((folder/'.one_use_started.json').read_text())
    if (marker.get('source_revision')!=manifest['source_revision']
            or receipt.get('source_revision')!=manifest['source_revision']
            or not isinstance(marker.get('lease_id'),str)
            or marker['lease_id']!=receipt.get('lease_id')
            or marker.get('owner')!='owner-20261128-swaag-core'
            or marker.get('no_automatic_replay') is not True):
        raise ValueError('Live original native model admission not bound to the actual one-use record')
    files=list((folder/'sessions').glob('*/complete_history.jsonl'))
    if len(files)!=1 or files[0].is_symlink() or files[0].stat().st_size>50_000_000:
        raise ValueError('Exactly one bounded original durable event journal required')
    original_raw=files[0].read_bytes()
    rows=[json.loads(line) for line in original_raw.decode().splitlines() if line.strip()]
    if not 4<=len(rows)<=4096:
        raise ValueError('Original native session absent, truncated, or excessive')
    prev=None
    for index,row in enumerate(rows):
        event=HistoryEvent(**row)
        if row.get('sequence')!=index+1 or row.get('session_id')!=receipt.get('session_id'):
            raise ValueError('Original native session event sequence/correlation invalid')
        verify_event_integrity(event,prev)
        prev=event.hash
    kinds=Counter(row['type'] for row in rows)
    models=[r for r in rows if r['type']=='model_request_sent']
    responses=[r for r in rows if r['type']=='model_response_received']
    called=[r for r in rows if r['type']=='tool_called']
    result=[r for r in rows if r['type']=='tool_result']
    ordinary=[r for r in rows if r['type']=='message_added']
    first_response=responses[0] if responses else {}
    source=(first_response.get('payload') or {}).get('provider_native_tool_fragments')
    provider_call=None; fragments_valid=False
    if isinstance(source,list) and 1<=len(source)<=4096:
        try:
            collector=NativeToolCallAccumulator(max_calls=1,max_chunks=4096)
            for fragment in source:
                collector.add({'choices':[{'index':0,'delta':{'tool_calls':[fragment]}}]})
            native=collector.finish()
            if len(native)==1 and native[0].function_name=='calculator':
                provider_call=native[0];fragments_valid=True
        except (ValueError,RuntimeError,TypeError):
            pass
    offer=models[0]['payload'].get('request') if models else None
    final=models[-1]['payload'].get('request') if models else None
    first_budget=models[0]['payload'].get('budget_report') if models else None
    final_budget=models[-1]['payload'].get('budget_report') if models else None
    tool_expected=bool(len(result)==1 and result[0]['payload'].get('output',{}).get('result')==42
                       and result[0]['payload'].get('validated_input',{}).get('expression','').replace(' ','')=='17+25')
    accepted_final=bool(len(responses)==2 and responses[-1]['payload'].get('native_final_stream_done') is True
                        and responses[-1]['payload'].get('completion',{}).get('finish_reason')=='stop'
                        and responses[-1]['payload'].get('native_final_request_event_hash')==models[-1]['hash']
                        and len(result)==1
                        and responses[-1]['payload'].get('native_original_result_event_hash')==result[0]['hash']) if len(models)==2 else False
    completion=(responses[-1]['payload'].get('completion') or {}) if len(responses)==2 else {}
    exact_model_content=(isinstance(completion.get('text'),str) and '42' in completion['text'])
    checks={
        'frozen_original_git_user_schema_and_config':True,
        'original_durable_hash_chain_verified':True,
        'one_exact_source_user_message':len(ordinary)==2 and ordinary[0]['payload'].get('message',{}).get('role')=='user'
            and ordinary[0]['payload']['message'].get('content')==TASK
            and ordinary[0]['payload']['message'].get('metadata',{}).get('source')=='native_broker_original_user',
        'one_live_native_provider_original_plus_one_final':len(models)==len(responses)==2
            and len({r['payload'].get('call_id') for r in models})==2
            and [r['payload'].get('call_id') for r in models]==[r['payload'].get('call_id') for r in responses],
        'exact_advertised_registered_calculator_schema':bool(offer and offer.get('model')==MODEL
            and [m.get('role') for m in offer.get('messages',[])]==['system','user']
            and offer.get('messages',[])[1].get('content')==TASK
            and offer.get('tool_choice')=='required'
            and len(offer.get('tools',[]))==1
            and offer['tools'][0].get('function',{}).get('name')=='calculator'
            and offer['tools'][0].get('function',{}).get('parameters')==CalculatorTool.input_schema),
        'exact_reported_original_and_final_context_budgets':all(isinstance(b,dict)
            and type(b.get('exact_native_input_tokens')) is int and b['exact_native_input_tokens']>0
            and b.get('model_free_source_confirmation') is True
            and b.get('required_tokens',0)<=b.get('context_limit',-1)
            for b in (first_budget,final_budget)),
        'original_actual_native_sse_function_id_and_arguments':fragments_valid and bool(provider_call)
            and isinstance(provider_call.arguments.get('expression'),str)
            and provider_call.arguments['expression'].replace(' ','')=='17+25'
            and first_response['payload'].get('native_tool_action_accepted') is True
            and first_response['payload'].get('model_http_request_sent') is True,
        'one_real_registered_calculator_call_and_correct_result':len(called)==len(result)==1
            and called[0]['payload'].get('tool_name')=='calculator'
            and called[0]['payload'].get('tool_input',{}).get('expression','').replace(' ','')=='17+25'
            and tool_expected,
        'real_provider_call_id_retained_in_original_tool_source':bool(provider_call and len(called)==1 and len(result)==1
            and called[0]['payload'].get('call_id')==result[0]['payload'].get('call_id')
            and (result[0]['payload'].get('provider_call_id')==provider_call.provider_call_id
                 or called[0]['payload'].get('call_id')==provider_call.provider_call_id)),
        'final_model_roles_and_provider_original_function_id':bool(final and provider_call
            and [m.get('role') for m in final.get('messages',[])]==['system','user','assistant','tool']
            and len(final['messages'][2].get('tool_calls',[]))==1
            and final['messages'][2]['tool_calls'][0].get('id')==provider_call.provider_call_id
            and final['messages'][3].get('tool_call_id')==provider_call.provider_call_id
            and json.loads(final['messages'][3]['content']).get('result')==42),
        'verified_final_native_stream_and_supported_answer':accepted_final and exact_model_content,
        'completed_durable_user_assistant_turn':kinds['turn_started']==kinds['turn_finished']==1
            and rows[-1]['type']=='turn_finished' and len(ordinary)==2
            and ordinary[-1]['payload'].get('message',{}).get('role')=='assistant'
            and ordinary[-1]['payload'].get('message',{}).get('content')==completion.get('text')
            and ordinary[-1]['payload']['message'].get('metadata',{}).get('source')=='native_broker_verified_final_answer',
        'no_extra_tools_model_retries_or_side_effects':kinds['tool_called']==1
            and kinds['tool_error']==kinds['model_retry_scheduled']==kinds['model_call_failed']==0
            and kinds['model_request_sent']==2,
        'real_process_original_completion_receipt':receipt.get('native_response_verified') is True
            and receipt.get('status')=='original_source_complete_pending_independent_verifier'
            and receipt.get('last_durable_event_hash')==rows[-1]['hash']
            and type(receipt.get('elapsed_seconds')) in (float,int)
            and 0<receipt['elapsed_seconds']<1200,
    }
    return {'status':'verified_first_pass' if all(checks.values()) else 'failed_or_unverified',
            'checks':checks,'passed':sum(bool(v) for v in checks.values()),'total':len(checks),
            'source_revision':manifest['source_revision'],
            'model':MODEL,'model_request_count':len(models),
            'original_provider_call_id_hash':sha(provider_call.provider_call_id.encode()) if provider_call else None,
            'input_roles':[([m.get('role') for m in r['payload'].get('request',{}).get('messages',[])]) for r in models],
            'source_journal_sha256':sha(original_raw),
            'elapsed_seconds':receipt.get('elapsed_seconds'),
            'provider_reported_input_tokens':[r['payload'].get('completion',{}).get('prompt_tokens_reported') for r in responses],
            'final_answer_sha256':sha(str(completion.get('text','')).encode()),
            'no_model_or_tool_execution_by_verifier':True}


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,required=True)
    parser.add_argument('--evidence',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists():
        raise ValueError('Refuse to overwrite any previous independent verdict')
    verdict=check(args.repo,args.evidence)
    args.out.write_text(json.dumps(verdict,indent=2,sort_keys=True)+'\n')
    print('INDEPENDENT_ORIGINAL_NATIVE_QWEN_VERDICT',json.dumps({
        'status':verdict['status'],'passed':verdict['passed'],'total':verdict['total'],
        'model_requests':verdict['model_request_count']}))
    return 0 if verdict['status']=='verified_first_pass' else 3


if __name__=='__main__':
    raise SystemExit(main())
