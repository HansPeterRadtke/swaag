#!/usr/bin/env python3
"""Independent read-only verdict for one real two-worker SWAAG source trial.

Does not call any model or execute any tools, mutate source files or replay a
worker. The actual model must use the registered AST tool in each independent
worker session and return exact Git-derived source facts.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from datetime import datetime
import hashlib
import os
import json
from pathlib import Path
import subprocess
import sqlite3

from swaag.events import verify_event_integrity
from swaag.types import HistoryEvent

from scripts.demos.nov29_real_two_scoped_workers_once import MODEL, _sha, _trial, _typed_schema


def check(repo:Path,evidence:Path,*,scenario: str = 'legacy', test_fixture: bool = False) -> dict:
    trial_format, source_pair = _trial(scenario)
    manifest=json.loads((evidence/'manifest.json').read_text())
    finished=json.loads((evidence/'result.json').read_text())
    marker=json.loads((evidence/'.original_once_started.json').read_text())
    if (manifest.get('schema')!=trial_format or manifest.get('model')!=MODEL or
            manifest.get('project')!='owner-20261128-swaag-core' or manifest.get('repo')!=str(repo) or
            marker.get('git_rev')!=manifest.get('git_rev') or
            subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()!=manifest['git_rev'] or
            subprocess.check_output(['git','-C',str(repo),'status','--porcelain'],text=True).strip()):
        raise ValueError('Original manifest/source/one-use authority not verified')
    if (finished.get('schema')!=trial_format or finished.get('never_retry_original') is not True or
            set(finished.get('workers',{}))!={'a','b'} or
            set(manifest.get('sources',{}))!={'a','b'}):
        raise ValueError('Incomplete two-worker original result')
    # The independent verifier must derive the oracle from Git, not trust a
    # manifest's declared numbers or permit an edited runner/verifier.
    for name,key in (('scripts/demos/nov29_real_two_scoped_workers_once.py','runner_sha256'),
                     ('scripts/demos/verify_nov29_real_two_scoped_workers_once.py','verifier_sha256')):
        raw = subprocess.check_output(['git','-C',str(repo),'show','HEAD:'+name],timeout=14)
        if _sha(raw)!=manifest.get(key):
            raise ValueError('Original runner/verifier Git identity differs from manifest')
    if scenario=='typed' and (manifest.get('caller_output_schema')!=_typed_schema() or
            json.loads((evidence/'caller-output-schema.json').read_text())!=_typed_schema()):
        raise ValueError('Exact caller terminal schema not preserved')
    outputs={}; checks={}; oracle_total=0
    session_ids=[]; source_evidence=[]
    for side,relative in zip(('a','b'),source_pair):
        declared=manifest['sources'][side]
        if declared['original_relative_source']!=relative:
            raise ValueError('Worker source assignment changed')
        original_blob=subprocess.check_output(['git','-C',str(repo),'show','HEAD:'+relative],timeout=14)
        functions = [n.name for n in ast.parse(original_blob, filename=relative).body
                     if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name.startswith('test_')]
        if (not functions or type(declared.get('test_count')) is not int or
                declared['test_count']!=len(functions) or declared.get('first_test')!=functions[0]):
            raise ValueError('Independent Git AST oracle differs from declared source facts')
        oracle_total += len(functions)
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
        if (counts['model_request_sent']<1 or counts['model_request_sent']!=counts['model_response_received']
                or counts['model_call_failed'] or counts['tool_error']):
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
        read_requests = [e for e in events if e.event_type=='file_read_requested']
        read_results = [e for e in events if e.event_type=='filesystem_read']
        if (len(read_requests)!=1 or len(read_results)!=1 or
                any(e.payload.get('path')!=str(staged) for e in read_requests+read_results) or
                not calls[0].sequence < read_requests[0].sequence < read_results[0].sequence < tool_results[0].sequence or
                read_results[0].payload.get('text') != original_blob.decode('utf-8')):
            raise ValueError('Exact original permitted file-read receipts missing or changed')
        try:
            answer=json.loads(result['result'])
        except (TypeError,ValueError) as exc:
            raise ValueError('Worker final answer was not strict JSON') from exc
        if (not isinstance(answer,dict) or set(answer)!={'count','first_test'} or
                type(answer['count']) is not int or answer['count']!=declared['test_count'] or
                answer['first_test']!=declared['first_test']):
            raise ValueError('Worker model final response did not match independent exact Git AST oracle')
        finished_turns=[e for e in events if e.event_type=='turn_finished']
        if (len(finished_turns)!=1 or finished_turns[0].payload.get('status','completed')!='completed' or
                finished_turns[0].payload.get('termination_reason') or
                finished_turns[0].payload.get('assistant_text')!=result['result'] or
                finished_turns[0].sequence<=tool_results[0].sequence):
            raise ValueError('Worker canonical terminal answer differs from recorded result')
        # A read-only verifier may not run WorkerStore's schema migrations or
        # checkpoint original WAL evidence. Only inspect a closed original.
        db=session_root/'workers.sqlite3'
        wal=db.with_name(db.name+'-wal')
        if not db.is_file() or db.is_symlink() or (wal.exists() and wal.stat().st_size):
            raise ValueError('Worker database is not a closed immutable read-only original')
        connection=sqlite3.connect(db.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
        try:
            row=connection.execute('SELECT status, session_id, result FROM workers WHERE worker_id=?',
                                   (result['worker_id'],)).fetchone()
            if scenario=='typed':
                created=connection.execute("SELECT payload_json FROM worker_events WHERE worker_id=? AND event_type='worker_created'",(result['worker_id'],)).fetchall()
                completed=connection.execute("SELECT payload_json FROM worker_events WHERE worker_id=? AND event_type='worker_completed'",(result['worker_id'],)).fetchall()
                if (len(created)!=1 or len(completed)!=1 or
                        json.loads(created[0][0]).get('caller_output_spec')!={'schema':_typed_schema(),'mechanical_fields':{},'terminal_output':True} or
                        json.loads(completed[0][0]).get('structured_output')!=answer):
                    raise ValueError('Original durable typed caller authority/result missing')
        finally:
            connection.close()
        if row!=('completed',session_id,result['result']):
            raise ValueError('Worker durable status/result differs from source events')
        if result['elapsed_seconds']<=0:
            raise ValueError('Measured worker duration is invalid')
        requests=[event for event in events if event.event_type=='model_request_sent']
        responses=[event for event in events if event.event_type=='model_response_received']
        def timestamp(value):
            return datetime.fromisoformat(value.replace('Z','+00:00'))
        model_intervals=[]
        seen_call_ids=set()
        for request,response in zip(requests,responses):
            call_id=request.payload.get('call_id')
            if (not isinstance(call_id,str) or not call_id or call_id in seen_call_ids or
                    call_id!=response.payload.get('call_id') or request.sequence>=response.sequence):
                raise ValueError('Model request/response IDs are not source-correlated')
            seen_call_ids.add(call_id)
            model_intervals.append(round((timestamp(response.timestamp)-timestamp(request.timestamp)).total_seconds(),3))
        try:
            terminal=json.loads(responses[-1].payload['completion']['text'])
        except (KeyError,TypeError,ValueError) as exc:
            raise ValueError('Original model terminal response missing or not structured') from exc
        if scenario=='typed':
            from swaag.structured_output import decode_caller_terminal_json
            terminal=decode_caller_terminal_json(responses[-1].payload['completion']['text'])
            terminal_matches=(terminal=={'decision':{'complete':True,'result':answer}} and
                              result.get('structured_output')==answer and
                              finished_turns[0].payload.get('caller_terminal_output')==answer)
        else:
            terminal_matches=isinstance(terminal,dict) and terminal.get('assistant_message')==result['result']
        if (not terminal_matches or
                responses[-1].sequence<=tool_results[0].sequence or
                responses[-1].sequence>=finished_turns[0].sequence):
            raise ValueError('Original model terminal response differs from durable result')
        if scenario in ('split','typed'):
            kinds=[r.payload.get('kind') for r in requests]
            if (len(kinds)<3 or kinds[-1]!='action_terminal_response' or
                    'action_tool_call' not in kinds):
                raise ValueError('Split-responsibility model request provenance missing')
            if scenario=='typed':
                from swaag.grammar import caller_terminal_result_contract
                schema=caller_terminal_result_contract(_typed_schema()).json_schema
                wire=requests[-1].payload['request']
                declared_schema=wire.get('response_format',{}).get('json_schema',{}).get('schema')
                if test_fixture:
                    declared_schema=wire.get('json_schema')
                if declared_schema!=schema or any(x.payload.get('kind')=='caller_structured_output' for x in requests):
                    raise ValueError('Exact direct typed terminal wire contract missing or regenerated')
                if finished_turns[0].payload.get('budget_reports')!=[x.payload['budget_report'] for x in requests]:
                    raise ValueError('Direct typed terminal turn lost admitted budget evidence')
            if not test_fixture:
                if scenario=='typed' and (marker.get('booking_resource')!='thor/resident-qwen-coder' or
                        not isinstance(marker.get('booking_id'),str) or not marker['booking_id'].startswith('bk_') or
                        type(marker.get('booking_generation')) is not int or marker['booking_generation']<=0 or
                        marker.get('worker_host') not in ('nitro','thor','jetson')):
                    raise ValueError('Current named-service booking provenance missing')
                admissions=evidence/'dispatch-admissions'
                expected_paths=[admissions/f'{side}-{n:03d}.json' for n in range(1,len(requests)+1)]
                actual_paths=sorted(admissions.glob(f'{side}-*.json'))
                if actual_paths!=expected_paths or any(p.is_symlink() for p in actual_paths):
                    raise ValueError('Exact per-dispatch broker admission receipts missing')
                for n,(path,request,response) in enumerate(zip(expected_paths,requests,responses),1):
                    admission=json.loads(path.read_text())
                    if (admission.get('side')!=side or admission.get('ordinal')!=n or
                            admission.get('lease')!=marker.get('lease') or
                            admission.get('owner')!='owner-20261128-swaag-core' or
                            admission.get('model')!=MODEL or admission.get('idle_slot_observed') is not True or
                            admission.get('provider_post_not_yet_sent') is not True or
                            not timestamp(request.timestamp)<=timestamp(admission['verified_at'])<=timestamp(response.timestamp)):
                        raise ValueError('Per-dispatch broker admission provenance differs from original request')
                    if scenario=='typed' and any(admission.get(k)!=marker.get(k) for k in
                            ('booking_id','booking_generation','booking_resource','worker_host')):
                        raise ValueError('Typed dispatch named booking identity differs from original')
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
    if (outputs['a']['count']+outputs['b']['count'] != oracle_total or
            manifest.get('expected_combined_count')!=oracle_total):
        raise ValueError('Parent source-grounded aggregation is incorrect')
    checks['two_distinct_worker_sessions_with_disjoint_source_permissions']=True
    checks['combined_git_AST_count_source_grounded']=True
    return {'status':('local_controller_fixture' if test_fixture else 'verified_first_pass') if all(checks.values()) else 'failed',
            'checks':checks,'passed':sum(checks.values()),'total':len(checks),
            'original_git_revision':manifest['git_rev'],'model_alias':manifest['model'],'scenario':scenario,
            'source_evidence':source_evidence,'combined_count':sum(x['count'] for x in outputs.values()),
            'native_model_function_items_verified':False,
            'limitation':'The controller assigned two real model-driven WorkerManager tasks; the parent model did not choose the subtasks. This verifies native SWAAG workers and structured agent action/tool results, not provider-native model role/function item integration or general multiworker autonomy.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',required=True,type=Path)
    parser.add_argument('--evidence',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--scenario',choices=('legacy','split','typed'),default='legacy')
    a=parser.parse_args()
    if a.out.exists():raise ValueError('Original verdict exists; never overwrite')
    report=check(a.repo,a.evidence,scenario=a.scenario)
    fd=os.open(a.out,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    with os.fdopen(fd,'w') as out:
        out.write(json.dumps(report,indent=2,sort_keys=True)+'\n')
        out.flush();os.fsync(out.fileno())
    print('ORIGINAL_INDEPENDENT_REAL_WORKER_VERDICT',report['status'],report['passed'],report['total'])
    return 0 if report['status']=='verified_first_pass' else 3


if __name__=='__main__':
    raise SystemExit(main())
