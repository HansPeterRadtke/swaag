#!/usr/bin/env python3
"""New independent C original: genuine Qwen two native AST tools IN ONE response.

Unlike the previously rejected scenario B, this task reads another distinct
source-file pair and explicitly asks for two provider-native calls in a single
model response. It is one-use, brokered, source-pinned and read-only.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import time

from swaag.config import load_config
from swaag.native_batch_source_agent import execute_brokered_native_two_source_batch_once
from swaag.native_broker_agent import verify_shared_broker_admission
from swaag.native_loopback_agent import _broker_private_native_root
from swaag.runtime import AgentRuntime
from swaag.tools.builtin import PythonSourceStructureTool
from scripts.demos.nov29_native_broker_original_oneuse import MODEL,sha,write_new,json_new,git

SCHEMA='swaag-native-two-source-single-provider-response-new-original-C-v1'
SESSION='owner-swaag-original-native-two-file-batch-C-20261129'
FIRST='tests/test_native_batch_source_agent.py'
SECOND='tests/test_native_tool_protocol.py'
FILES=(FIRST,SECOND)
SOURCES=(
 'src/swaag/native_batch_source_agent.py',
 'src/swaag/native_loopback_agent.py',
 'src/swaag/native_pure_dispatch.py',
 'src/swaag/native_tool_protocol.py',
 'src/swaag/native_tool_messages.py',
 'src/swaag/native_multi_source_agent.py',
 'src/swaag/model.py',
 'scripts/demos/nov29_native_batch_two_source_C_once.py',
 'scripts/demos/verify_nov29_native_batch_two_source_C_once.py',
 *FILES,
)
OPT_IN='SWAAG_NATIVE_BROKER_NEW_C_TWO_SOURCE_BATCH_ONEUSE'


def task(repo:Path)->str:
    return (
       'Use only the registered python_source_structure function exactly TWICE '
       'IN ONE native assistant tool_calls response, using TWO different call IDs, '
       'in this exact order. First inspect '+str(repo/FIRST)+'. '
       'Second inspect '+str(repo/SECOND)+'. '
       'After both real tool results, return only strict JSON with exact keys '
       '{"first":{"count":integer,"first_test":string},'
       '"second":{"count":integer,"first_test":string},'
       '"combined_count":integer}. Each named result must match its own '
       'real Python AST tool result, then give the combined count. '
       'Do not execute, write or import source. Do not guess a result '
       'from the source filename, and do not call any other tool.'
    )


def source_snapshot(repo:Path):
    if not repo.is_absolute() or not repo.is_dir() or repo.is_symlink():
        raise ValueError('Exact original clean absolute Git source required')
    if git(repo,'status','--porcelain'):
        raise ValueError('Cannot freeze source while any concurrent owner code is dirty')
    rev=git(repo,'rev-parse','HEAD')
    if len(rev)!=40:raise ValueError('Missing exact frozen original SHA-1 revision')
    hashes={};oracle={}
    for name in SOURCES:
        p=repo/name
        if not p.is_file() or p.is_symlink():
            raise ValueError('Original batch source file absent or symlinked: '+name)
        data=p.read_bytes()
        if data!=subprocess.check_output(['git','-C',str(repo),'show','HEAD:'+name],timeout=15):
            raise ValueError('Original Git blob differs from actual read-only source')
        hashes[name]=sha(data)
        if name in FILES:
            tests=[x.name for x in ast.parse(data,filename=name).body
                   if isinstance(x,(ast.FunctionDef,ast.AsyncFunctionDef))
                   and x.name.startswith('test_')]
            if not tests:raise ValueError('Original file has no top-level test functions')
            oracle[name]={'source_sha256':sha(data),'test_count':len(tests),'first_test':tests[0]}
    return rev,hashes,oracle


def config_text(repo:Path,folder:Path)->str:
    model_url=_broker_private_native_root()+'/v1'
    return f'''# Exact one-use genuine Qwen native two-source BATCH C original.
[model]
base_url = "{model_url}"
completion_endpoint = "/chat/completions"
profile_name = "{MODEL}"
provider_name = "llama.cpp"
context_limit = 262144
remote_context_limit_fallback = 262144
cache_enabled = false
max_retries = 0
seed = 20261129
connect_timeout_seconds = 5
timeout_seconds = 80
max_generation_wall_seconds = 155
chat_template_kwargs = {{ enable_thinking = false }}

[tools]
enabled = ["python_source_structure"]
read_roots = ["{repo}"]
allow_stateful_tools = true
allow_side_effect_tools = false
staged_discovery = false

[sessions]
root = "{folder/'sessions'}"
write_projections = true

[agent_data]
root = "{folder/'agent-data'}"

[logging]
file_path = "{folder/'operations.jsonl'}"
'''


def prepare(repo:Path,folder:Path)->dict:
    if (not folder.is_absolute() or folder.exists() or folder.is_symlink()
            or repo==folder or repo in folder.parents):
        raise ValueError('Fresh owner private batch C source evidence required')
    revision,hashes,oracle=source_snapshot(repo)
    text=task(repo);config=config_text(repo,folder)
    original={'schema':SCHEMA,'source_repo':str(repo),'source_revision':revision,
       'source_sha256':hashes,'oracle':oracle,
       'expected_total_count':sum(x['test_count'] for x in oracle.values()),
       'first_source':str(repo/FIRST),'second_source':str(repo/SECOND),
       'original_user_sha256':sha(text.encode()),'config_sha256':sha(config.encode()),
       'model':MODEL,'model_url':_broker_private_native_root()+'/v1',
       'native_tool':'python_source_structure',
       'native_tool_schema_sha256':sha(json.dumps(PythonSourceStructureTool.input_schema,sort_keys=True).encode()),
       'one_provider_response_must_have_exactly_two_distinct_native_calls':True,
       'stateful_read_only_only':True,'side_effects_allowed':False,
       'model_posts_during_prepare':0,'created_at':datetime.now(timezone.utc).isoformat()}
    folder.mkdir(mode=0o700,parents=False)
    write_new(folder/'task.txt',text.encode())
    write_new(folder/'config.toml',config.encode())
    json_new(folder/'manifest.json',original)
    return original


def verify_preflight(repo:Path,folder:Path)->dict:
    if not folder.is_dir() or folder.is_symlink():
        raise ValueError('Exact original batch C source missing')
    m=json.loads((folder/'manifest.json').read_text())
    rev,hashes,oracle=source_snapshot(repo)
    if (m.get('schema')!=SCHEMA or m.get('source_revision')!=rev
            or m.get('source_repo')!=str(repo) or m.get('source_sha256')!=hashes
            or m.get('oracle')!=oracle
            or m.get('expected_total_count')!=sum(x['test_count'] for x in oracle.values())
            or m.get('first_source')!=str(repo/FIRST) or m.get('second_source')!=str(repo/SECOND)
            or m.get('original_user_sha256')!=sha((folder/'task.txt').read_bytes())
            or (folder/'task.txt').read_text()!=task(repo)
            or m.get('config_sha256')!=sha((folder/'config.toml').read_bytes())
            or m.get('native_tool')!='python_source_structure'
            or m.get('native_tool_schema_sha256')!=sha(json.dumps(PythonSourceStructureTool.input_schema,sort_keys=True).encode())
            or m.get('model')!=MODEL or m.get('model_url')!=_broker_private_native_root()+'/v1'
            or m.get('one_provider_response_must_have_exactly_two_distinct_native_calls') is not True
            or m.get('stateful_read_only_only') is not True
            or m.get('side_effects_allowed') is not False):
        raise ValueError('Original immutable C source/task/broker/permission profile has changed')
    if any((folder/file).exists() for file in ('.original_one_use_started.json','result.json','sessions')):
        raise ValueError('Original C model/provider effect possible; never replay the prior one-use request')
    c=load_config([str(folder/'config.toml')])
    if (c.model.base_url!=m['model_url'] or c.model.profile_name!=MODEL
            or c.model.max_retries!=0 or c.model.cache_enabled
            or c.tools.enabled!=['python_source_structure']
            or not c.tools.allow_stateful_tools or c.tools.allow_side_effect_tools
            or c.tools.read_roots!=[repo]):
        raise ValueError('Current original registered source reader permissions revoked')
    return m


def run_once(repo:Path,folder:Path,lease_id:str)->int:
    m=verify_preflight(repo,folder)
    if os.environ.get(OPT_IN)!='1':
        raise ValueError('Explicit new independent C batch owner model opt-in missing')
    runtime=AgentRuntime(load_config([str(folder/'config.toml')]))
    broker=verify_shared_broker_admission(runtime,lease_id=lease_id,
                                          cancel_check=lambda:False,require_idle=True)
    json_new(folder/'.original_one_use_started.json',{
      'source_revision':m['source_revision'],'source_manifest_sha256':sha((folder/'manifest.json').read_bytes()),
      'owner':broker.owner,'model_alias':broker.model_alias,'lease_id':lease_id,
      'new_original_oneuse_before_provider_POST':True,
      'original_process_pid':os.getpid(),
      'started_at':datetime.now(timezone.utc).isoformat()})
    started=time.monotonic()
    result={'project':'owner-20261128-swaag-core','source_revision':m['source_revision'],
            'session_id':SESSION,'lease_id':lease_id,'status':'unverified',
            'model_alias':MODEL,'no_retry_of_uncertain_original_effect':True}
    try:
        state=runtime.create_or_load_session(SESSION)
        batch=execute_brokered_native_two_source_batch_once(
          runtime,session_id=state.session_id,user_request=(folder/'task.txt').read_text(),
          first_source_path=m['first_source'],second_source_path=m['second_source'],
          lease_id=lease_id,cancel_check=lambda:False,explicit_native_batch_opt_in=True,
          max_tool_tokens=512,max_final_tokens=384)
        result.update({'status':'real_model_complete_pending_independent_verification',
                       'provider_native_call_ids_sha256':list(batch.actual_provider_function_id_hashes),
                       'real_registered_tool_result_hashes':list(batch.original_source_result_event_hashes),
                       'first_model_provider_response_event_hash':batch.original_first_provider_response_event_hash,
                       'final_model_provider_response_event_hash':batch.final_provider_response_event_hash,
                       'final_assistant_sha256':sha(batch.final_assistant_text.encode())})
    except Exception as exc:
        result.update({'status':'failed_or_unverified','error_type':type(exc).__name__,
                       'error_text':str(exc)[:300],'uncertain_model_request_never_retried':True})
    finally:
        result['elapsed_seconds']=round(time.monotonic()-started,3)
        result['ended_at']=datetime.now(timezone.utc).isoformat()
        try:
            rows=runtime.history.read_history(SESSION)
            result['source_event_counts']=dict(Counter(e.event_type for e in rows))
            result['source_last_event_hash']=rows[-1].hash if rows else None
        except Exception as exc:
            result['history_readback_error_type']=type(exc).__name__
        json_new(folder/'result.json',result)
    print('NEW_QWEN_NATIVE_BATCH_C_ORIGINAL_RESULT',json.dumps({k:result.get(k) for k in
       ('status','error_type','elapsed_seconds','source_event_counts')},sort_keys=True))
    return 0 if result['status']=='real_model_complete_pending_independent_verification' else 3


def main()->int:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,required=True)
    ap.add_argument('--evidence',type=Path,required=True)
    options=ap.add_mutually_exclusive_group(required=True)
    options.add_argument('--prepare',action='store_true')
    options.add_argument('--run',action='store_true')
    ap.add_argument('--lease-id',default='')
    a=ap.parse_args()
    if a.prepare:
        m=prepare(a.repo,a.evidence)
        print('BATCH_C_PREPARED_WITHOUT_PROVIDER_EFFECT',json.dumps({
            'source_revision':m['source_revision'],'expected_count':m['expected_total_count'],
            'source_file_count':2,'evidence':str(a.evidence)}))
        return 0
    return run_once(a.repo,a.evidence,a.lease_id)

if __name__=='__main__':raise SystemExit(main())
