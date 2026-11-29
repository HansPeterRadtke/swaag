#!/usr/bin/env python3
"""One distinct real Qwen provider-native function call, source-journaled once.

This is not the earlier original native no-send probe. A new immutable
source-pinned request is broker-admitted separately, and the original model
request is never automatically repeated after possible transport effects.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from swaag.config import load_config
from swaag.native_broker_agent import (
    execute_native_brokered_readonly_round_trip_once,verify_shared_broker_admission,
)
from swaag.runtime import AgentRuntime
from swaag.tools.builtin import CalculatorTool

MODEL='qwen3-coder-30b-a3b-instruct-q4-k-m'
_PRIVATE_ROOT=os.environ.get("SWAAG_BROKERED_NATIVE_MODEL_URL", "").strip().rstrip("/")
URL=(_PRIVATE_ROOT if _PRIVATE_ROOT.endswith("/v1") else _PRIVATE_ROOT+"/v1") if _PRIVATE_ROOT else ""
SOURCE_FILES=('src/swaag/native_broker_agent.py','src/swaag/model.py',
              'src/swaag/native_loopback_agent.py','src/swaag/native_pure_dispatch.py')
TASK=('Use the advertised registered calculator exactly once with expression '
      '17 + 25, then give the actual result of the registered tool. '
      'This is an explicitly scoped read-only developer native-function protocol check.')
SESSION='brokered-native-original-new-once-20261129'
OPT_IN='SWAAG_NOV29_BROKERED_NATIVE_ONEUSE'
SCHEMA='swaag-native-broker-original-oneuse-v1'


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_new(path: Path, data: bytes) -> None:
    fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'wb') as output:
        output.write(data);output.flush();os.fsync(output.fileno())


def json_new(path: Path, data: dict) -> None:
    write_new(path,(json.dumps(data,indent=2,sort_keys=True)+'\n').encode())


def git(repo: Path,*args: str) -> str:
    return subprocess.check_output(['git','-C',str(repo),*args],text=True,timeout=12).strip()


def source_snapshot(repo: Path) -> dict[str,str]:
    if not repo.is_absolute() or not repo.is_dir() or repo.is_symlink():
        raise ValueError('Original source must be a real absolute Git worktree')
    if git(repo,'status','--porcelain'):
        raise ValueError('Do not freeze original native task over dirty source')
    snapshot={}
    for name in SOURCE_FILES:
        path=repo/name
        if not path.is_file() or path.is_symlink():
            raise ValueError('Original native source file unavailable: '+name)
        raw=path.read_bytes()
        committed=subprocess.check_output(['git','-C',str(repo),'show','HEAD:'+name],timeout=10)
        if committed!=raw:
            raise ValueError('Source path differs from frozen original Git commit: '+name)
        snapshot[name]=sha(raw)
    return snapshot


def config_text(folder: Path) -> str:
    return f'''# Exact broker-gated private native Qwen ONE-USE calculator proof.
[model]
base_url = "{URL}"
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
enabled = ["calculator"]
allow_stateful_tools = false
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
        raise ValueError('New owner-private evidence directory required outside the source checkout')
    from swaag.native_loopback_agent import _broker_private_native_root
    expected=_broker_private_native_root()
    if URL!=expected+"/v1":
        raise ValueError("Original broker-native one-use profile requires process-local private endpoint")
    files=source_snapshot(repo)
    revision=git(repo,'rev-parse','HEAD')
    if len(revision)!=40:
        raise ValueError('Original source commit has no exact revision')
    tool=CalculatorTool()
    schema_sha=sha(json.dumps(tool.input_schema,sort_keys=True).encode())
    cfg=config_text(folder)
    folder.mkdir(mode=0o700,parents=False)
    write_new(folder/'task.txt',TASK.encode())
    write_new(folder/'config.toml',cfg.encode())
    manifest={'schema':SCHEMA,'source_revision':revision,'source_repo':str(repo),
              'source_sha256':files,'model':MODEL,'model_base_url':URL,
              'native_function_name':'calculator','native_tool_schema_sha256':schema_sha,
              'fixed_expression':'17 + 25','expected_result':42,
              'user_sha256':sha(TASK.encode()),'config_sha256':sha(cfg.encode()),
              'only_pure_tool_authorized':True,'unrestricted_shell_writes_network_tools':False,
              'first_model_request_not_yet_sent':True,
              'prepared_at':datetime.now(timezone.utc).isoformat()}
    json_new(folder/'manifest.json',manifest)
    return manifest


def verify_preflight(repo: Path,folder: Path) -> dict:
    if not folder.is_dir() or folder.is_symlink():
        raise ValueError('Prepared original evidence root missing or symlinked')
    manifest=json.loads((folder/'manifest.json').read_text())
    if (manifest.get('schema')!=SCHEMA or manifest.get('source_repo')!=str(repo)
            or manifest.get('source_revision')!=git(repo,'rev-parse','HEAD')
            or manifest.get('source_sha256')!=source_snapshot(repo)
            or manifest.get('model')!=MODEL or manifest.get('model_base_url')!=URL
            or manifest.get('only_pure_tool_authorized') is not True
            or manifest.get('native_function_name')!='calculator'
            or manifest.get('native_tool_schema_sha256')!=sha(json.dumps(CalculatorTool.input_schema,sort_keys=True).encode())
            or manifest.get('user_sha256')!=sha((folder/'task.txt').read_bytes())
            or manifest.get('config_sha256')!=sha((folder/'config.toml').read_bytes())):
        raise ValueError('Original native source/authority/task manifest changed; deny attempt')
    if any((folder/name).exists() for name in ('.one_use_started.json','result.json','sessions','original-model-console.log')):
        raise ValueError('Prior possible native provider effect: never replay or overwrite')
    cfg=load_config([str(folder/'config.toml')])
    if (cfg.model.profile_name!=MODEL or cfg.model.base_url!=URL or
            cfg.model.cache_enabled or cfg.model.max_retries!=0 or
            cfg.tools.enabled!=['calculator'] or cfg.tools.allow_side_effect_tools or
            cfg.tools.allow_stateful_tools or cfg.model.completion_endpoint!='/chat/completions'):
        raise ValueError('Native permissioned runtime config differs from original manifest')
    return manifest


def run_one(repo: Path,folder: Path,lease_id: str) -> int:
    original=verify_preflight(repo,folder)
    if os.environ.get(OPT_IN)!='1':
        raise ValueError('Distinct original native Qwen request opt-in absent')
    cfg=load_config([str(folder/'config.toml')]);runtime=AgentRuntime(cfg)
    # Authenticated Raspi broker and exact Thor /slots must be checked BEFORE
    # consuming the original one-use marker. The adapter will recheck before
    # the first and the second actual model POST independently.
    permit=verify_shared_broker_admission(runtime,lease_id=lease_id,
                                           cancel_check=lambda:False,require_idle=True)
    start=datetime.now(timezone.utc).isoformat()
    json_new(folder/'.one_use_started.json',{'source_revision':original['source_revision'],
        'lease_id':lease_id,'owner':permit.owner,'model_alias':permit.model_alias,
        'started_at':start,'no_automatic_replay':True})
    started=time.monotonic();receipt={'started_at':start,'source_revision':original['source_revision'],
        'lease_id':lease_id,'session_id':SESSION,'model':MODEL,
        'native_response_verified':False,'original_model_effect_not_replayed':True}
    try:
        session=runtime.create_or_load_session(SESSION)
        receipt['session_id']=session.session_id
        result=execute_native_brokered_readonly_round_trip_once(
            runtime,session_id=session.session_id,user_request=TASK,
            function_name='calculator',lease_id=lease_id,
            cancel_check=lambda:False,native_broker_execution_opt_in=True,
            max_native_tool_tokens=192,max_final_answer_tokens=192,
        )
        receipt.update({'native_response_verified':True,
            'final_answer_sha256':sha(result.final_assistant_text.encode()),
            'first_provider_call_id':result.tool_conversation.source_references[0]['provider_call_id'],
            'native_final_model_wall_seconds':result.final_model_wall_seconds,
            'native_final_prompt_tokens_reported':result.final_model_prompt_tokens,
            'native_final_completion_tokens_reported':result.final_model_completion_tokens,
            'status':'original_source_complete_pending_independent_verifier'})
    except Exception as exc:
        receipt.update({'status':'failed_or_unverified','error_type':type(exc).__name__,
                        'error_text':str(exc)[:320],
                        'possible_original_provider_effect_not_retried':True})
    finally:
        receipt['elapsed_seconds']=round(time.monotonic()-started,3)
        receipt['completed_at']=datetime.now(timezone.utc).isoformat()
        try:
            originals=runtime.history.read_history(receipt['session_id'])
            from collections import Counter
            count=Counter(e.event_type for e in originals)
            receipt['history_event_counts']=dict(count)
            receipt['last_durable_event_hash']=originals[-1].hash if originals else None
        except Exception as exc:
            receipt['history_readback_error_type']=type(exc).__name__
        json_new(folder/'result.json',receipt)
    print('NATIVE_BROKER_ONEUSE_ACTUAL_RECEIPT',json.dumps({
        k:receipt.get(k) for k in ('status','error_type','elapsed_seconds',
            'history_event_counts','native_final_model_wall_seconds')},sort_keys=True))
    return 0 if receipt['native_response_verified'] else 3


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,required=True)
    parser.add_argument('--evidence',type=Path,required=True)
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--lease-id',default='')
    args=parser.parse_args()
    if args.prepare==args.run:
        parser.error('Choose exactly one of prepare or run')
    if args.prepare:
        frozen=prepare(args.repo,args.evidence)
        print('NATIVE_BROKER_PREPARED_NO_MODEL_POST',json.dumps({
            'source_revision':frozen['source_revision'],
            'source_repo':frozen['source_repo'],'evidence':str(args.evidence)}))
        return 0
    return run_one(args.repo,args.evidence,args.lease_id)


if __name__=='__main__':
    raise SystemExit(main())
