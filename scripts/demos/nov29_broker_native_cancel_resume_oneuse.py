#!/usr/bin/env python3
"""New, source-pinned REAL Qwen native tool then canceled pre-final/resume case.

Two deliberately separate OS processes and TWO separately admitted Raspi owner
broker leases are required. No original model request or registered tool may be
replayed after the first process records its exact accepted tool_result.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time

from swaag.config import load_config
from swaag.events import verify_event_integrity
from swaag.native_broker_agent import (
    execute_native_brokered_readonly_round_trip_once,
    resume_verified_native_broker_final_answer_once,
    verify_shared_broker_admission,
)
from swaag.native_loopback_agent import _broker_private_native_root
from swaag.native_tool_protocol import NativeToolCallProtocolError
from swaag.runtime import AgentRuntime
from swaag.tools.builtin import CalculatorTool
from scripts.demos.nov29_native_broker_original_oneuse import (
    MODEL, URL, config_text, git, json_new, sha, write_new,
)

SCHEMA='swaag-native-cancel-pre-final-real-reconnect-v1'
SESSION='swaag-native-original-pre-final-cancel-fresh-20261129'
TASK=('Use the one advertised registered calculator function exactly once to '
      'compute (9 * 7) - 2. Use the actual tool result, not mental arithmetic. '
      'The controller will deliberately interrupt the conversation after '
      'the registered tool result has been durably saved and before it sends '
      'the final model request. A different authorized process must finish '
      'the answer using the exact original model-issued tool-call ID.')
EXPRESSION='9*7-2'
EXPECTED_RESULT=61
FIRST_OPTIN='SWAAG_NOV29_NATIVE_CANCEL_ORIGINAL_ONCE'
RESUME_OPTIN='SWAAG_NOV29_NATIVE_RESUME_FINAL_ONLY_ONCE'
SOURCES=(
    'src/swaag/native_broker_agent.py','src/swaag/native_loopback_agent.py',
    'src/swaag/native_pure_dispatch.py','src/swaag/model.py',
    'scripts/demos/nov29_broker_native_cancel_resume_oneuse.py',
    'scripts/demos/verify_nov29_broker_native_cancel_resume_oneuse.py',
)


def snapshot(repo: Path) -> dict[str,str]:
    if not repo.is_absolute() or not repo.is_dir() or repo.is_symlink():
        raise ValueError('Exact absolute source revision is required')
    if git(repo,'status','--porcelain'):
        raise ValueError('Never freeze a fresh original over other workers dirty source')
    files={}
    for name in SOURCES:
        path=repo/name
        if not path.is_file() or path.is_symlink():
            raise ValueError('Source file absent or linked: '+name)
        raw=path.read_bytes()
        if subprocess.check_output(['git','-C',str(repo),'show','HEAD:'+name],timeout=12)!=raw:
            raise ValueError('Original source byte discrepancy from frozen Git blob: '+name)
        files[name]=sha(raw)
    return files


def prepare(repo: Path,folder: Path) -> dict:
    if (not folder.is_absolute() or folder.exists() or folder.is_symlink()
            or repo in folder.parents):
        raise ValueError('A new isolated owner-private evidence directory is required')
    if URL!=_broker_private_native_root()+'/v1':
        raise ValueError('Exactly one process-local private numeric model endpoint required')
    hashes=snapshot(repo)
    cfg=config_text(folder)
    manifest={'schema':SCHEMA,'source_repo':str(repo),
        'source_revision':git(repo,'rev-parse','HEAD'),'source_sha256':hashes,
        'task_sha256':sha(TASK.encode()),'config_sha256':sha(cfg.encode()),
        'model_alias':MODEL,'model_url':URL,
        'tool_name':'calculator',
        'native_tool_schema_sha256':sha(json.dumps(CalculatorTool.input_schema,sort_keys=True).encode()),
        'expression':EXPRESSION,'expected_result':EXPECTED_RESULT,
        'two_separately_broker_admitted_processes':True,
        'original_first_lease_must_differ_from_resumed_second_lease':True,
        'side_effect_tools_allowed':False,
        'source_prepare_sends_model_requests':False,
        'created_at':datetime.now(timezone.utc).isoformat()}
    folder.mkdir(parents=False,mode=0o700)
    write_new(folder/'task.txt',TASK.encode())
    write_new(folder/'config.toml',cfg.encode())
    json_new(folder/'manifest.json',manifest)
    return manifest


def verify_prepared(repo: Path,folder: Path, *, stage: str) -> dict:
    if not folder.is_dir() or folder.is_symlink():
        raise ValueError('Source-bound original evidence directory is absent')
    m=json.loads((folder/'manifest.json').read_text())
    if (m.get('schema')!=SCHEMA or m.get('source_repo')!=str(repo)
            or m.get('source_revision')!=git(repo,'rev-parse','HEAD')
            or m.get('source_sha256')!=snapshot(repo)
            or m.get('task_sha256')!=sha((folder/'task.txt').read_bytes())
            or (folder/'task.txt').read_text()!=TASK
            or m.get('config_sha256')!=sha((folder/'config.toml').read_bytes())
            or m.get('model_alias')!=MODEL or m.get('model_url')!=URL
            or m.get('tool_name')!='calculator' or m.get('expression')!=EXPRESSION
            or m.get('expected_result')!=EXPECTED_RESULT
            or m.get('native_tool_schema_sha256')!=sha(json.dumps(CalculatorTool.input_schema,sort_keys=True).encode())
            or m.get('side_effect_tools_allowed') is not False):
        raise ValueError('Original source, model, permission or task manifest has changed')
    cfg=load_config([str(folder/'config.toml')])
    if (cfg.model.base_url!=URL or cfg.model.profile_name!=MODEL or cfg.model.max_retries!=0
            or cfg.model.cache_enabled or cfg.tools.enabled!=['calculator']
            or cfg.tools.allow_side_effect_tools or cfg.tools.allow_stateful_tools):
        raise ValueError('Registered calculator and no-retry model configuration revoked')
    first=(folder/'first-started.json').exists()
    result=(folder/'first-result.json').exists()
    second=(folder/'resume-started.json').exists()
    if stage=='first' and (first or result or second or (folder/'sessions').exists()):
        raise ValueError('An original provider effect might have been sent: never replay first stage')
    if stage=='resume' and (not first or not result or second or (folder/'resume-result.json').exists()):
        raise ValueError('Original pre-final stage absent or final provider effect possible: never replay')
    return m


def source_phase_evidence(runtime: AgentRuntime) -> dict:
    rows=runtime.history.read_history(SESSION)
    previous=None
    for idx,row in enumerate(rows):
        if row.session_id!=SESSION or row.sequence!=idx+1:
            raise ValueError('Original native source event order or session changed')
        verify_event_integrity(row,previous)
        previous=row.hash
    c=Counter(e.event_type for e in rows)
    return {'source_events':len(rows),'source_event_counts':dict(c),
            'last_event_hash':rows[-1].hash if rows else None,
            'latest_event_type':rows[-1].event_type if rows else None}


def _current_process_pid() -> int:
    """Observable process identity for strict original/second-worker separation."""
    return os.getpid()


def run_first(repo: Path, folder: Path, lease_id: str) -> int:
    m=verify_prepared(repo,folder,stage='first')
    if os.environ.get(FIRST_OPTIN)!='1':
        raise ValueError('Explicit new one-use native cancellation experiment not opted in')
    runtime=AgentRuntime(load_config([str(folder/'config.toml')]))
    session=runtime.create_or_load_session(SESSION)
    permit=verify_shared_broker_admission(runtime,lease_id=lease_id,
        cancel_check=lambda:False,require_idle=True)
    json_new(folder/'first-started.json',{'source_revision':m['source_revision'],
        'first_lease_id':lease_id,'original_owner':permit.owner,
        'one_use_source_committed_before_provider_post':True,
        'pid':_current_process_pid(),'started_at':datetime.now(timezone.utc).isoformat()})
    started=time.monotonic()
    result={'phase':'original_native_provider_tool_before_final','source_revision':m['source_revision'],
            'session_id':SESSION,'first_lease_id':lease_id,'original_process_pid':_current_process_pid(),
            'cancel_callback_armed':True,'final_provider_model_request_sent':False,
            'original_model_or_tool_effect_never_retried':True,'status':'unverified'}

    def cancel_after_real_tool_result() -> bool:
        # Normal cancellation flow, not a test mutation or pre-wired tool call.
        # It remains false through the entire real first streamed provider
        # request and tool effect, becomes true only when the *real* durable
        # tool_result is present in the original source history.
        return any(e.event_type=='tool_result' for e in runtime.history.read_history(SESSION))

    try:
        execute_native_brokered_readonly_round_trip_once(
            runtime,session_id=session.session_id,user_request=TASK,function_name='calculator',
            lease_id=lease_id,cancel_check=cancel_after_real_tool_result,
            native_broker_execution_opt_in=True,
            max_native_tool_tokens=192,max_final_answer_tokens=192,
        )
        result['status']='unverified_cancel_failed_model_final_was_sent_or_completed'
    except NativeToolCallProtocolError as exc:
        result['error_type']=type(exc).__name__
        result['error_message']=str(exc)[:250]
        result['status']='cancelled_after_verified_tool_result_pre_final' if 'canceled' in str(exc) else 'failed_or_unverified'
    except Exception as exc:
        result['status']='failed_or_unverified'
        result['error_type']=type(exc).__name__
        result['error_message']=str(exc)[:250]
    finally:
        result.update(source_phase_evidence(runtime))
        result['elapsed_seconds']=round(time.monotonic()-started,3)
        result['recorded_at']=datetime.now(timezone.utc).isoformat()
        count=result['source_event_counts']
        complete=(result['status']=='cancelled_after_verified_tool_result_pre_final'
            and count.get('model_request_sent')==1 and count.get('model_response_received')==1
            and count.get('tool_called')==count.get('tool_result')==1
            and count.get('model_call_failed',0)==count.get('tool_error',0)==0
            and count.get('turn_finished',0)==0
            and result['latest_event_type']=='tool_result')
        if not complete:result['status']='failed_or_unverified'
        json_new(folder/'first-result.json',result)
    print('REAL_NATIVE_CANCEL_ORIGINAL_RECEIPT',json.dumps({k:result.get(k) for k in
         ('status','elapsed_seconds','source_event_counts','error_type')},sort_keys=True))
    return 0 if result['status']=='cancelled_after_verified_tool_result_pre_final' else 3


def _original_first_process_still_live(pid: int) -> bool:
    """Prevent a second real OS process racing the original possible effect."""
    return Path('/proc',str(pid)).exists()


def run_resume(repo: Path,folder: Path,lease_id: str) -> int:
    m=verify_prepared(repo,folder,stage='resume')
    if os.environ.get(RESUME_OPTIN)!='1':
        raise ValueError('Separate new owner authorization for final-only recovery missing')
    original=json.loads((folder/'first-result.json').read_text())
    marker=json.loads((folder/'first-started.json').read_text())
    if (original.get('status')!='cancelled_after_verified_tool_result_pre_final'
            or original.get('source_revision')!=m['source_revision']
            or original.get('source_event_counts',{}).get('model_request_sent')!=1
            or original.get('source_event_counts',{}).get('tool_result')!=1
            or original.get('latest_event_type')!='tool_result'
            or original.get('original_process_pid')!=marker.get('pid')
            or original.get('first_lease_id')!=marker.get('first_lease_id')
            or lease_id==marker.get('first_lease_id')):
        raise ValueError('Exact original first source or separately renewed model lease absent')
    if _original_first_process_still_live(marker['pid']):
        raise ValueError('Original first process PID still exists; do not race an unfinished original')
    runtime=AgentRuntime(load_config([str(folder/'config.toml')]))
    before=source_phase_evidence(runtime)
    if (before['last_event_hash']!=original['last_event_hash']
            or before['source_event_counts']!=original['source_event_counts']):
        raise ValueError('Original completed source result changed before separate resume')
    permit=verify_shared_broker_admission(runtime,lease_id=lease_id,
        cancel_check=lambda:False,require_idle=True)
    json_new(folder/'resume-started.json',{'source_revision':m['source_revision'],
        'source_last_event_hash':before['last_event_hash'],
        'first_lease_id':original['first_lease_id'],'resume_lease_id':lease_id,
        'owner':permit.owner,'pid':_current_process_pid(),
        'new_final_only_oneuse_effect_committed_before_model_post':True,
        'started_at':datetime.now(timezone.utc).isoformat()})
    started=time.monotonic()
    result={'phase':'only_new_final_provider_response_after_original_verified_tool',
        'source_revision':m['source_revision'],'first_lease_id':original['first_lease_id'],
        'resume_lease_id':lease_id,'first_last_event_hash':before['last_event_hash'],
        'status':'unverified','original_tool_not_reexecuted':True}
    try:
        answer=resume_verified_native_broker_final_answer_once(
            runtime,session_id=SESSION,lease_id=lease_id,cancel_check=lambda:False,
            native_broker_resume_opt_in=True,max_final_answer_tokens=192,
        )
        result.update({'status':'final_response_committed_pending_independent_verifier',
            'final_answer_sha256':sha(answer.final_assistant_text.encode()),
            'final_model_seconds':answer.final_model_wall_seconds,
            'final_model_prompt_tokens_reported':answer.final_model_prompt_tokens,
            'final_model_completion_tokens_reported':answer.final_model_completion_tokens})
    except Exception as exc:
        result.update({'status':'failed_or_unverified','error_type':type(exc).__name__,
            'error_message':str(exc)[:250],'uncertain_provider_request_not_retried':True})
    finally:
        result.update(source_phase_evidence(runtime))
        result['elapsed_seconds']=round(time.monotonic()-started,3)
        result['recorded_at']=datetime.now(timezone.utc).isoformat()
        json_new(folder/'resume-result.json',result)
    print('REAL_NATIVE_RESUMED_FINAL_RECEIPT',json.dumps({k:result.get(k) for k in
          ('status','elapsed_seconds','source_event_counts','error_type')},sort_keys=True))
    return 0 if result['status']=='final_response_committed_pending_independent_verifier' else 3


def main() -> int:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,required=True)
    ap.add_argument('--evidence',type=Path,required=True)
    actions=ap.add_mutually_exclusive_group(required=True)
    actions.add_argument('--prepare',action='store_true')
    actions.add_argument('--first',action='store_true')
    actions.add_argument('--resume',action='store_true')
    ap.add_argument('--lease-id',default='')
    args=ap.parse_args()
    if args.prepare:
        result=prepare(args.repo,args.evidence)
        print('NEW_NATIVE_CANCEL_RESUME_PREPARED_WITH_NO_MODEL_EFFECT',result['source_revision'])
        return 0
    if args.first:return run_first(args.repo,args.evidence,args.lease_id)
    return run_resume(args.repo,args.evidence,args.lease_id)


if __name__=='__main__':
    raise SystemExit(main())
