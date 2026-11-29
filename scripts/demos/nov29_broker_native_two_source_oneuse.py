#!/usr/bin/env python3
"""One new ORIGINAL resident Qwen two-step native AST task, never replayable.

The only permitted model-selected function in either stage is the existing
registered, read-only Python source AST reader. Two DIFFERENT permitted files
must be inspected sequentially, then the model must answer using both actual
results. All three Qwen requests require fresh owner broker/exchange checks.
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
from swaag.native_multi_source_agent import execute_brokered_two_native_source_inspections_once
from swaag.native_loopback_agent import _broker_private_native_root
from swaag.native_broker_agent import verify_shared_broker_admission
from swaag.runtime import AgentRuntime
from swaag.tools.builtin import PythonSourceStructureTool
from scripts.demos.nov29_native_broker_original_oneuse import MODEL,sha,write_new,json_new,git

SCHEMA='swaag-native-two-source-original-v1'
SESSION='swaag-native-verified-two-source-original-20261129'
FIRST='tests/test_native_broker_agent.py'
SECOND='tests/test_nov29_broker_native_cancel_resume_oneuse.py'
TWO_SOURCES=(FIRST,SECOND)
SOURCES=(
    'src/swaag/native_multi_source_agent.py',
    'src/swaag/native_tool_messages.py',
    'src/swaag/native_pure_dispatch.py',
    'src/swaag/native_broker_agent.py',
    'src/swaag/native_loopback_agent.py',
    'src/swaag/model.py',
    'scripts/demos/nov29_broker_native_two_source_oneuse.py',
    'scripts/demos/verify_nov29_broker_native_two_source_oneuse.py',
    *TWO_SOURCES,
)
OPTIN='SWAAG_BROKER_NATIVE_TWO_SOURCE_ORIGINAL_ONEUSE'


def original_user_request(repo: Path) -> str:
    return (
        'Use the registered python_source_structure tool twice, in this exact order, '
        'with two different source files. FIRST inspect '+str(repo/FIRST)+'. '
        'SECOND inspect '+str(repo/SECOND)+'. '
        'Only after BOTH real tool results, give the exact top-level test_ '
        'function declaration count and first such function name for EACH file, '
        'then their COMBINED count. The final answer must be ONLY strict JSON '
        'with fields first:{count,first_test}, second:{count,first_test}, '
        'combined_count, each matched to the corresponding file. '
        'Do not estimate any count, execute source, '
        'skip the second tool, or read a different path. These two source reads '
        'are a bounded, non-writing developer native-function test.'
    )


def frozen_source(repo: Path) -> tuple[str,dict[str,str],dict[str,dict]]:
    if not repo.is_absolute() or not repo.is_dir() or repo.is_symlink():
        raise ValueError('Original native task requires exact absolute Git source')
    if git(repo,'status','--porcelain'):
        raise ValueError('Dirty or concurrent source cannot authorize original native task')
    revision=git(repo,'rev-parse','HEAD')
    if len(revision)!=40:
        raise ValueError('Missing exact original canonical Git revision')
    hashes={}
    for name in SOURCES:
        p=repo/name
        if not p.is_file() or p.is_symlink():
            raise ValueError('Original source path unavailable or symlinked: '+name)
        raw=p.read_bytes()
        blob=subprocess.check_output(['git','-C',str(repo),'show','HEAD:'+name],timeout=15)
        if raw!=blob:
            raise ValueError('Original source differs from frozen Git blob: '+name)
        hashes[name]=sha(raw)
    originals={}
    for name in TWO_SOURCES:
        tree=ast.parse((repo/name).read_bytes(),filename=name)
        tests=[n.name for n in tree.body
               if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name.startswith('test_')]
        if not tests:
            raise ValueError('Source file has no declared top-level tests')
        originals[name]={'test_count':len(tests),'first_test':tests[0],
                         'source_sha256':hashes[name]}
    return revision,hashes,originals


def config_text(repo: Path,folder: Path) -> str:
    model_url=_broker_private_native_root()+'/v1'
    return f'''# Default-off original Qwen two sequential read-only AST tools.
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


def prepare(repo: Path,folder: Path) -> dict:
    if (not folder.is_absolute() or folder.exists() or folder.is_symlink()
            or repo==folder or repo in folder.parents):
        raise ValueError('A distinct empty private original evidence path is required')
    revision,hashes,oracle=frozen_source(repo)
    text=original_user_request(repo)
    cfg=config_text(repo,folder)
    schema_sha=sha(json.dumps(PythonSourceStructureTool.input_schema,sort_keys=True).encode())
    folder.mkdir(mode=0o700,parents=False)
    write_new(folder/'task.txt',text.encode())
    write_new(folder/'config.toml',cfg.encode())
    manifest={'schema':SCHEMA,'source_revision':revision,'source_repo':str(repo),
              'source_sha256':hashes,'model':MODEL,
              'model_url':_broker_private_native_root()+'/v1',
              'native_tool':'python_source_structure','tool_schema_sha256':schema_sha,
              'first_source':str(repo/FIRST),'second_source':str(repo/SECOND),
              'oracle':oracle,'expected_combined_count':sum(x['test_count'] for x in oracle.values()),
              'task_sha256':sha(text.encode()),'config_sha256':sha(cfg.encode()),
              'stateful_read_only_only':True,'side_effects_allowed':False,
              'original_model_posts_before_run':0,
              'frozen_at':datetime.now(timezone.utc).isoformat()}
    json_new(folder/'manifest.json',manifest)
    return manifest


def verify_preflight(repo: Path,folder: Path) -> dict:
    if not folder.is_dir() or folder.is_symlink():
        raise ValueError('Original private model source must be prepared')
    m=json.loads((folder/'manifest.json').read_text())
    revision,hashes,oracle=frozen_source(repo)
    if (m.get('schema')!=SCHEMA or m.get('source_repo')!=str(repo)
            or m.get('source_revision')!=revision
            or m.get('source_sha256')!=hashes or m.get('oracle')!=oracle
            or m.get('model')!=MODEL or m.get('model_url')!=_broker_private_native_root()+'/v1'
            or m.get('first_source')!=str(repo/FIRST) or m.get('second_source')!=str(repo/SECOND)
            or m.get('native_tool')!='python_source_structure'
            or m.get('tool_schema_sha256')!=sha(json.dumps(PythonSourceStructureTool.input_schema,sort_keys=True).encode())
            or m.get('expected_combined_count')!=sum(x['test_count'] for x in oracle.values())
            or m.get('task_sha256')!=sha((folder/'task.txt').read_bytes())
            or (folder/'task.txt').read_text()!=original_user_request(repo)
            or m.get('config_sha256')!=sha((folder/'config.toml').read_bytes())
            or m.get('stateful_read_only_only') is not True
            or m.get('side_effects_allowed') is not False):
        raise ValueError('Source/user/model/tool/oracle original manifest changed; no model POST')
    if any((folder/x).exists() for x in ('.original_one_use_started.json','result.json','sessions')):
        raise ValueError('Original model effect possible: never replay a previous one-use provider task')
    c=load_config([str(folder/'config.toml')])
    if (c.model.base_url!=m['model_url'] or c.model.profile_name!=MODEL
            or c.model.max_retries!=0 or c.model.cache_enabled
            or c.tools.enabled!=['python_source_structure']
            or not c.tools.allow_stateful_tools or c.tools.allow_side_effect_tools
            or c.tools.read_roots!=[repo]):
        raise ValueError('Original registered model and filesystem permission was revoked')
    return m


def run_once(repo: Path,folder: Path,lease_id: str) -> int:
    m=verify_preflight(repo,folder)
    if os.environ.get(OPTIN)!='1':
        raise ValueError('New independent two-step original model opt-in not present')
    runtime=AgentRuntime(load_config([str(folder/'config.toml')]))
    permit=verify_shared_broker_admission(runtime,lease_id=lease_id,
        cancel_check=lambda:False,require_idle=True)
    json_new(folder/'.original_one_use_started.json',{
        'source_revision':m['source_revision'],'source_manifest_sha256':sha((folder/'manifest.json').read_bytes()),
        'owner':permit.owner,'lease_id':lease_id,'model_alias':permit.model_alias,
        'process_pid':os.getpid(),'never_replay_original_model_or_tool_effect':True,
        'started_at':datetime.now(timezone.utc).isoformat(),
    })
    started=time.monotonic()
    receipt={'source_revision':m['source_revision'],'lease_id':lease_id,'model':MODEL,
             'session_id':SESSION,'status':'unverified','two_distinct_source_tool_results':False,
             'original_provider_effect_never_automatically_replayed':True}
    try:
        state=runtime.create_or_load_session(SESSION)
        result=execute_brokered_two_native_source_inspections_once(
            runtime,session_id=state.session_id,user_request=(folder/'task.txt').read_text(),
            first_source_path=m['first_source'],second_source_path=m['second_source'],
            lease_id=lease_id,cancel_check=lambda:False,explicit_two_step_opt_in=True,
            max_tool_tokens=256,max_final_tokens=384,
        )
        receipt.update({'status':'real_model_complete_pending_independent_verifier',
            'two_distinct_source_tool_results':True,
            'first_provider_call_id_sha256':sha(result.first_provider_call_id.encode()),
            'second_provider_call_id_sha256':sha(result.second_provider_call_id.encode()),
            'first_source_tool_result_event_hash':result.original_source_first_result_hash,
            'second_source_tool_result_event_hash':result.original_source_second_result_hash,
            'final_assistant_text_sha256':sha(result.final_assistant_text.encode()),
            'native_final_response_event_hash':result.final_response_event_hash,
        })
    except Exception as exc:
        receipt.update({'status':'failed_or_unverified','error_type':type(exc).__name__,
                        'error_text':str(exc)[:300],
                        'uncertain_provider_effect_is_not_retried':True})
    finally:
        receipt['elapsed_seconds']=round(time.monotonic()-started,3)
        receipt['recorded_at']=datetime.now(timezone.utc).isoformat()
        try:
            original=runtime.history.read_history(SESSION)
            receipt['history_event_counts']=dict(Counter(e.event_type for e in original))
            receipt['last_original_event_hash']=original[-1].hash if original else None
        except Exception as exc:
            receipt['original_history_readback_error_type']=type(exc).__name__
        json_new(folder/'result.json',receipt)
    print('ORIGINAL_QWEN_NATIVE_TWO_SOURCE_RESULT',json.dumps({k:receipt.get(k) for k in
       ('status','error_type','elapsed_seconds','history_event_counts')},sort_keys=True))
    return 0 if receipt['status']=='real_model_complete_pending_independent_verifier' else 3


def main() -> int:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,required=True)
    ap.add_argument('--evidence',type=Path,required=True)
    options=ap.add_mutually_exclusive_group(required=True)
    options.add_argument('--prepare',action='store_true')
    options.add_argument('--run',action='store_true')
    ap.add_argument('--lease-id',default='')
    args=ap.parse_args()
    if args.prepare:
        m=prepare(args.repo,args.evidence)
        print('TWO_SOURCE_ORIGINAL_PREPARED_NO_MODEL_POST',json.dumps({
            'source_revision':m['source_revision'],'oracle_combined_count':m['expected_combined_count'],
            'source_file_count':2,'evidence_dir':str(args.evidence)}))
        return 0
    return run_once(args.repo,args.evidence,args.lease_id)


if __name__=='__main__':raise SystemExit(main())
