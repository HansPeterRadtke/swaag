#!/usr/bin/env python3
"""Independent read-only verdict for one real two-worker SWAAG source trial.

Does not call any model or execute any tools, mutate source files or replay a
worker. The actual model must use the registered AST tool in each independent
worker session and return exact Git-derived source facts.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import os
import json
from pathlib import Path
import subprocess

from swaag.events import verify_event_integrity
from swaag.types import HistoryEvent
from swaag.workers import WorkerStore

from scripts.demos.nov29_real_two_scoped_workers_once import SOURCE_PAIR, FORMAT, _sha


def check(repo:Path,evidence:Path) -> dict:
    manifest=json.loads((evidence/'manifest.json').read_text())
    finished=json.loads((evidence/'result.json').read_text())
    marker=json.loads((evidence/'.original_once_started.json').read_text())
    if (manifest.get('schema')!=FORMAT or manifest.get('repo')!=str(repo) or
            marker.get('git_rev')!=manifest.get('git_rev') or
            subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()!=manifest['git_rev'] or
            subprocess.check_output(['git','-C',str(repo),'status','--porcelain'],text=True).strip()):
        raise ValueError('Original manifest/source/one-use authority not verified')
    if (finished.get('schema')!=FORMAT or finished.get('never_retry_original') is not True or
            set(finished.get('workers',{}))!={'a','b'} or
            manifest.get('expected_combined_count') != 14):
        raise ValueError('Incomplete two-worker original result')
    outputs={}; checks={}
    session_ids=[]; source_evidence=[]
    for side,relative in zip(('a','b'),SOURCE_PAIR):
        declared=manifest['sources'][side]
        if declared['original_relative_source']!=relative:
            raise ValueError('Worker source assignment changed')
        original_blob=subprocess.check_output(['git','-C',str(repo),'show','HEAD:'+relative],timeout=14)
        staged=Path(declared['staged_source'])
        if (staged.is_symlink() or not staged.is_file() or
                not staged.resolve().is_relative_to((evidence/'worker-scopes'/side).resolve()) or
                staged.read_bytes()!=original_blob or _sha(original_blob)!=declared['source_sha256']):
            raise ValueError('Untrusted worker scoped source or incorrect Git byte identity')
        result=finished['workers'][side]
        if result.get('status')!='completed' or result.get('original_source')!=relative:
            raise ValueError('Worker did not complete its distinct original source task')
        session_id=result['session_id'];session_ids.append(session_id)
        session_root=evidence/'sessions'/side
        journals=list(session_root.rglob('complete_history.jsonl'))
        if len(journals)!=1 or journals[0].is_symlink() or journals[0].stat().st_size>30_000_000:
            raise ValueError('Exactly one bounded original worker session journal needed')
        events=[HistoryEvent(**json.loads(line)) for line in journals[0].read_text().splitlines() if line.strip()]
        if not events or len(events)!=result['history_event_count'] or events[-1].hash!=result['last_history_hash']:
            raise ValueError('Worker exact current history event source missing or changed')
        previous=None
        for index,event in enumerate(events):
            if event.sequence!=index+1 or event.session_id!=session_id:
                raise ValueError('Worker canonical history session/sequence mismatch')
            verify_event_integrity(event,previous)
            previous=event.hash
        counts=Counter(x.event_type for x in events)
        if counts!=Counter(result['history_event_counts']):
            raise ValueError('Persisted worker model/tool counts differ from original receipt')
        if counts['model_request_sent']<1 or counts['model_request_sent']!=counts['model_response_received']:
            raise ValueError('Source-bound complete model requests missing')
        calls=[e for e in events if e.event_type=='tool_called']
        tool_results=[e for e in events if e.event_type=='tool_result']
        if len(calls)!=1 or len(tool_results)!=1 or calls[0].payload.get('tool_name')!='python_source_structure':
            raise ValueError('Worker did not use exactly one registered permitted source-reading AST tool')
        called=calls[0].payload
        if called.get('tool_input',{}).get('path')!=str(staged):
            raise ValueError('Worker called a source file outside its exact file authority')
        tool_result=tool_results[0].payload
        if tool_result.get('tool_name')!='python_source_structure' or tool_result.get('call_id')!=called.get('call_id'):
            raise ValueError('Worker tool result is not linked to its registered source call')
        output=tool_result.get('output')
        if not isinstance(output,dict) or output.get('source_sha256')!=declared['source_sha256'] or output.get('path')!=str(staged):
            raise ValueError('Tool output source identity differs from Git-pinned permitted file')
        functions=[e['name'] for e in output.get('top_level_functions',[]) if e['name'].startswith('test_')]
        if (output.get('counts',{}).get('top_level_test_functions')!=declared['test_count'] or
                not functions or functions[0]!=declared['first_test']):
            raise ValueError('AST test fact oracle disagrees with original actual tool output')
        for x in events:
            if x.event_type in ('filesystem_read','file_read_requested'):
                payload=x.payload
                if payload.get('path')!=str(staged):
                    raise ValueError('Worker read outside own permitted source root')
        try:
            answer=json.loads(result['result'])
        except (TypeError,ValueError) as exc:
            raise ValueError('Worker final answer was not strict JSON') from exc
        if (set(answer)!={'count','first_test'} or
                type(answer['count']) is not int or answer['count']!=declared['test_count'] or
                answer['first_test']!=declared['first_test']):
            raise ValueError('Worker model final response did not match independent exact Git AST oracle')
        store=WorkerStore(session_root)
        live_record=store.get(result['worker_id'])
        if live_record.status!='completed' or live_record.session_id!=session_id or live_record.result!=result['result']:
            raise ValueError('Worker durable status/result differs from source events')
        if result['elapsed_seconds']<=0:
            raise ValueError('Measured worker duration is invalid')
        requests=[event for event in events if event.event_type=='model_request_sent']
        responses=[event for event in events if event.event_type=='model_response_received']
        def timestamp(value):
            return datetime.fromisoformat(value.replace('Z','+00:00'))
        model_intervals=[]
        for request,response in zip(requests,responses):
            if request.payload.get('call_id') != response.payload.get('call_id'):
                raise ValueError('Model request/response IDs are not source-correlated')
            model_intervals.append(round((timestamp(response.timestamp)-timestamp(request.timestamp)).total_seconds(),3))
        tool_elapsed=round((timestamp(tool_results[0].timestamp)-timestamp(calls[0].timestamp)).total_seconds(),3)
        if any(n<0 for n in model_intervals) or tool_elapsed<0:
            raise ValueError('Original event chronology is inconsistent')
        outputs[side]=answer
        source_evidence.append({'worker_session_id':session_id,'source_git_sha256':declared['source_sha256'],
                                'count':answer['count'],'first_test':answer['first_test'],
                                'model_request_count':counts['model_request_sent'],
                                'registered_source_tool_count':len(calls),
                                'original_worker_elapsed_seconds':result['elapsed_seconds'],
                                'model_request_response_event_seconds':model_intervals,
                                'registered_source_tool_event_seconds':tool_elapsed,
                                'complete_original_history_sha256':_sha(journals[0].read_bytes())})
        checks[side+'_git_source_exact_permissioned_AST_tool_and_answer']=True
        checks[side+'_durable_worker_status_and_unmodified_history_chain']=True
    if len(set(session_ids))!=2:
        raise ValueError('Worker sessions are not distinct')
    if outputs['a']['count']+outputs['b']['count'] != manifest['expected_combined_count']:
        raise ValueError('Parent source-grounded aggregation is incorrect')
    checks['two_distinct_worker_sessions_with_disjoint_source_permissions']=True
    checks['combined_git_AST_count_source_grounded']=True
    return {'status':'verified_first_pass' if all(checks.values()) else 'failed',
            'checks':checks,'passed':sum(checks.values()),'total':len(checks),
            'original_git_revision':manifest['git_rev'],'model_alias':manifest['model'],
            'source_evidence':source_evidence,'combined_count':sum(x['count'] for x in outputs.values()),
            'native_model_function_items_verified':False,
            'limitation':'The controller assigned two real model-driven WorkerManager tasks; the parent model did not choose the subtasks. This verifies native SWAAG workers and structured agent action/tool results, not provider-native model role/function item integration or general multiworker autonomy.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',required=True,type=Path)
    parser.add_argument('--evidence',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    a=parser.parse_args()
    if a.out.exists():raise ValueError('Original verdict exists; never overwrite')
    report=check(a.repo,a.evidence)
    fd=os.open(a.out,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    with os.fdopen(fd,'w') as out:
        out.write(json.dumps(report,indent=2,sort_keys=True)+'\n')
        out.flush();os.fsync(out.fileno())
    print('ORIGINAL_INDEPENDENT_REAL_WORKER_VERDICT',report['status'],report['passed'],report['total'])
    return 0 if report['status']=='verified_first_pass' else 3


if __name__=='__main__':
    raise SystemExit(main())
