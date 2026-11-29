#!/usr/bin/env python3
"""Distinct owner-original real provider-native AST source-inspection task.

It does not resend the prior completed calculator original or reuse its lease.
A fresh native provider `tool_calls` response must name the registered scoped
non-executing Python AST reader and return a source-linked final answer.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time

from swaag.config import load_config
from swaag.native_broker_agent import (
    verify_shared_broker_admission,execute_native_brokered_readonly_round_trip_once,
)
from swaag.native_loopback_agent import _broker_private_native_root
from swaag.runtime import AgentRuntime
from swaag.tools.builtin import PythonSourceStructureTool
from scripts.demos.nov29_native_broker_original_oneuse import (
    MODEL,URL,sha,write_new,json_new,git,
)

TARGET='tests/test_native_broker_agent.py'
ORIGINAL_SOURCES=(
    TARGET,'src/swaag/native_broker_agent.py','src/swaag/native_loopback_agent.py',
    'src/swaag/native_pure_dispatch.py',
)
SESSION='brokered-native-ast-source-new-once-20261129'
SCHEMA='swaag-native-broker-ast-original-oneuse-v1'
OPT_IN='SWAAG_NOV29_BROKERED_NATIVE_AST_ORIGINAL_ONEUSE'


def snapshot(repo: Path) -> tuple[dict[str,str],dict]:
    if not repo.is_absolute() or not repo.is_dir() or repo.is_symlink():
        raise ValueError('Exact clean owner-private source required')
    if git(repo,'status','--porcelain'):
        raise ValueError('Never overwrite concurrently dirty source')
    hashed={}
    for name in ORIGINAL_SOURCES:
        path=repo/name
        if not path.is_file() or path.is_symlink():
            raise ValueError('Source path unavailable or symlinked: '+name)
        raw=path.read_bytes()
        if subprocess.check_output(['git','-C',str(repo),'show','HEAD:'+name],timeout=12)!=raw:
            raise ValueError('Frozen source differs from actual Git revision')
        hashed[name]=sha(raw)
    raw=(repo/TARGET).read_bytes()
    tests=[node.name for node in ast.parse(raw).body
           if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and node.name.startswith('test_')]
    if not tests:
        raise ValueError('Exact original target contains no top-level test declarations')
    return hashed,{'target':TARGET,'source_sha256':sha(raw),'test_count':len(tests),'first_test_name':tests[0]}


def task_text(repo: Path) -> str:
    return ("Use the registered python_source_structure function exactly once to inspect the "
        "real Python source file at " + str(repo/TARGET) + ". "
        "Return the exact count of top-level test_ function declarations and the "
        "exact first such function name reported by that real AST tool. "
        "Do not execute Python source, invent a count, call other tools or change files. "
        "This is a new read-only source-backed native-function developer task.")


def config_text(repo: Path,folder: Path) -> str:
    return f'''# One-use registered PythonSourceStructureTool provider-native challenge.
[model]
base_url = "{URL}"
completion_endpoint = "/chat/completions"
profile_name = "{MODEL}"
provider_name = "llama.cpp"
context_limit = 262144
remote_context_limit_fallback = 262144
cache_enabled = false
max_retries = 0
seed = 20261130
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
    if not folder.is_absolute() or folder.exists() or folder.is_symlink() or repo in folder.parents:
        raise ValueError('Use fresh non-symlink owner-private evidence outside source')
    if URL!=_broker_private_native_root()+"/v1":
        raise ValueError('Explicit current process-local native endpoint setting is mandatory')
    sources,oracle=snapshot(repo)
    cfg=config_text(repo,folder);task=task_text(repo)
    schema_sha=sha(json.dumps(PythonSourceStructureTool.input_schema,sort_keys=True).encode())
    revision=git(repo,'rev-parse','HEAD')
    folder.mkdir(mode=0o700,parents=False)
    write_new(folder/'task.txt',task.encode())
    write_new(folder/'config.toml',cfg.encode())
    manifest={'schema':SCHEMA,'source_repo':str(repo),'source_revision':revision,
        'source_sha256':sources,'oracle':oracle,'model':MODEL,'base_url':URL,
        'tool_name':'python_source_structure','tool_schema_sha256':schema_sha,
        'task_sha256':sha(task.encode()),'config_sha256':sha(cfg.encode()),
        'read_roots':[str(repo)],'side_effect_tools_allowed':False,
        'prepared_at':datetime.now(timezone.utc).isoformat(),
        'no_original_model_request_sent_during_prepare':True}
    json_new(folder/'manifest.json',manifest)
    return manifest


def verify_preflight(repo: Path,folder: Path) -> dict:
    if not folder.is_dir() or folder.is_symlink():
        raise ValueError('Frozen source task not prepared')
    manifest=json.loads((folder/'manifest.json').read_text())
    sources,oracle=snapshot(repo)
    if (manifest.get('schema')!=SCHEMA or manifest.get('source_repo')!=str(repo)
            or manifest.get('source_revision')!=git(repo,'rev-parse','HEAD')
            or manifest.get('source_sha256')!=sources or manifest.get('oracle')!=oracle
            or manifest.get('tool_name')!='python_source_structure'
            or manifest.get('model')!=MODEL or manifest.get('base_url')!=URL
            or manifest.get('read_roots')!=[str(repo)]
            or manifest.get('side_effect_tools_allowed') is not False
            or manifest.get('tool_schema_sha256')!=sha(json.dumps(PythonSourceStructureTool.input_schema,sort_keys=True).encode())
            or manifest.get('task_sha256')!=sha((folder/'task.txt').read_bytes())
            or manifest.get('config_sha256')!=sha((folder/'config.toml').read_bytes())):
        raise ValueError('Original AST source/permission manifest changed')
    if any((folder/n).exists() for n in ('.one_use_started.json','result.json','sessions')):
        raise ValueError('Original AST model effect possible: do not replay')
    cfg=load_config([str(folder/'config.toml')])
    if (cfg.model.base_url!=URL or cfg.model.profile_name!=MODEL
            or cfg.model.cache_enabled or cfg.model.max_retries!=0
            or cfg.tools.enabled!=['python_source_structure']
            or cfg.tools.allow_side_effect_tools or not cfg.tools.allow_stateful_tools
            or cfg.tools.read_roots!=[repo]):
        raise ValueError('Scoped native AST reader config has changed')
    return manifest


def run_once(repo: Path,folder: Path,lease_id: str) -> int:
    manifest=verify_preflight(repo,folder)
    if os.environ.get(OPT_IN)!='1':
        raise ValueError('Explicit new AST native original one-use opt-in absent')
    runtime=AgentRuntime(load_config([str(folder/'config.toml')]))
    admit=verify_shared_broker_admission(runtime,lease_id=lease_id,
                                         cancel_check=lambda:False,require_idle=True)
    json_new(folder/'.one_use_started.json',{'source_revision':manifest['source_revision'],
        'lease_id':lease_id,'owner':admit.owner,'no_replay':True,
        'started_at':datetime.now(timezone.utc).isoformat()})
    started=time.monotonic()
    receipt={'source_revision':manifest['source_revision'],'lease_id':lease_id,
             'status':'unverified','model':MODEL,'original_provider_effect_not_replayed':True,
             'session_id':SESSION}
    try:
        state=runtime.create_or_load_session(SESSION)
        result=execute_native_brokered_readonly_round_trip_once(
            runtime,session_id=state.session_id,user_request=(folder/'task.txt').read_text(),
            function_name='python_source_structure',lease_id=lease_id,
            cancel_check=lambda:False,native_broker_execution_opt_in=True,
            max_native_tool_tokens=256,max_final_answer_tokens=256)
        receipt.update({'status':'model_complete_pending_independent_verifier',
            'final_answer_sha256':sha(result.final_assistant_text.encode()),
            'provider_native_call_id_hash':sha(result.tool_conversation.source_references[0]['provider_call_id'].encode()),
            'final_model_seconds':result.final_model_wall_seconds,'first_provider_response_hash':result.tool_conversation.original_provider_response_event_hash})
    except Exception as exc:
        receipt.update({'status':'failed_or_unverified','error_type':type(exc).__name__,
            'error_text':str(exc)[:320],'uncertain_original_not_automatically_replayed':True})
    finally:
        receipt['elapsed_seconds']=round(time.monotonic()-started,3)
        try:
            rows=runtime.history.read_history(SESSION)
            from collections import Counter
            receipt['event_counts']=dict(Counter(e.event_type for e in rows))
            receipt['last_event_hash']=rows[-1].hash if rows else None
        except Exception as exc:
            receipt['history_readback_error_type']=type(exc).__name__
        json_new(folder/'result.json',receipt)
    print('NATIVE_AST_BROKER_ORIGINAL_RECEIPT',json.dumps({k:receipt.get(k) for k in (
        'status','error_type','elapsed_seconds','event_counts')}))
    return 0 if receipt['status']=='model_complete_pending_independent_verifier' else 3


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,required=True)
    parser.add_argument('--evidence',type=Path,required=True)
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--lease-id',default='')
    args=parser.parse_args()
    if args.prepare==args.run:
        parser.error('Select exactly one of prepare or run')
    if args.prepare:
        manifest=prepare(args.repo,args.evidence)
        print('PRIVATE_NATIVE_AST_PREPARED_NO_MODEL_POST',json.dumps({
            'revision':manifest['source_revision'],'target':TARGET,
            'evidence':str(args.evidence)}))
        return 0
    return run_once(args.repo,args.evidence,args.lease_id)


if __name__=='__main__':
    raise SystemExit(main())
