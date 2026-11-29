#!/usr/bin/env python3
"""Independent source-oracle for real native batch F two separate OS processes.

Never issues a provider request or runs a tool. First verify the original
unsent-final source prefix and distinct original/final owner leases; only
then reuse the established full 14-point Git/native-role/AST verifier.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path

from scripts.demos.nov29_native_batch_two_source_F_pause_once import (
    configure_F, SCHEMA, SESSION, FIRST, SECOND, FILES,
)
from scripts.demos import nov29_native_batch_two_source_C_once as base
from scripts.demos import verify_nov29_native_batch_two_source_C_once as oracle
from scripts.demos.nov29_native_broker_original_oneuse import sha
from swaag.events import verify_event_integrity
from swaag.types import HistoryEvent


def configure_verifier_F():
    configure_F()
    for name in ('SCHEMA','SESSION','MODEL','FIRST','SECOND','FILES','SOURCES'):
        setattr(oracle,name,getattr(base,name))


def check(repo:Path,folder:Path)->dict:
    configure_verifier_F()
    # The original F source owner and manifest are checked independently by
    # the C validator below, not inferred from the filename or Git HEAD.
    m=json.loads((folder/'manifest.json').read_text())
    first=json.loads((folder/'initial-stage-result.json').read_text())
    marker=json.loads((folder/'.original_one_use_started.json').read_text())
    final=json.loads((folder/'result.json').read_text())
    resumed=json.loads((folder/'.final_once_started.json').read_text())
    files=list((folder/'sessions').glob('*/complete_history.jsonl'))
    if len(files)!=1 or files[0].is_symlink():
        raise ValueError('Exactly one immutable source session journal required')
    complete=files[0].read_bytes()
    if len(complete)>60_000_000:
        raise ValueError('Unbounded original F journal')
    prefix_len=first.get('original_source_journal_prefix_bytes')
    if type(prefix_len) is not int or prefix_len<128 or prefix_len>=len(complete):
        raise ValueError('Missing protected pre-final original event boundary')
    prefix=complete[:prefix_len]
    if (sha(prefix)!=first.get('original_source_journal_prefix_sha256') or
            sha(prefix)!=sha(complete[:prefix_len]) or
            prefix[-1:]!=b'\n' or
            final.get('source_prefix_intact') is not True):
        raise ValueError('Original initial source journal mutated before final replay')
    initial=[HistoryEvent(**json.loads(line)) for line in prefix.decode().splitlines() if line.strip()]
    if not initial or initial[-1].hash!=first.get('original_source_last_event_hash'):
        raise ValueError('Original pre-final source last event hash changed')
    previous=None
    for index,event in enumerate(initial):
        if event.sequence!=index+1 or event.session_id!=SESSION:
            raise ValueError('First-process native source session sequence invalid')
        verify_event_integrity(event,previous)
        previous=event.hash
    counts=Counter(e.event_type for e in initial)
    orig=first.get('original_source_event_counts')
    if (orig!=dict(counts) or counts['model_request_sent']!=1 or
            counts['model_response_received']!=1 or counts['tool_called']!=2 or
            counts['tool_result']!=2 or counts['file_read_requested']!=2 or
            counts['filesystem_read']!=2 or counts['turn_finished']!=0 or
            counts['completion_evaluated']!=0 or counts['model_call_failed']!=0 or
            counts['tool_error']!=0 or initial[-1].event_type!='tool_result' or
            first.get('status')!='two_real_source_tools_completed_final_unsent' or
            first.get('cancel_after_two_tool_results_observed') is not True or
            first.get('read_only_final_source_eligible') is not True):
        raise ValueError('First original did not stop after exactly two real source results')
    first_pid=first.get('first_process_pid')
    final_pid=final.get('final_stage_process_pid')
    if (type(first_pid) is not int or type(final_pid) is not int or first_pid<=0 or
            final_pid<=0 or first_pid==final_pid or
            first_pid!=marker.get('original_process_pid') or
            final_pid!=resumed.get('fresh_final_process_pid') or
            first.get('original_first_lease_id')!=marker.get('lease_id') or
            final.get('original_first_lease_id')!=marker.get('lease_id') or
            resumed.get('original_first_lease_id')!=marker.get('lease_id') or
            resumed.get('new_final_lease_id')!=final.get('lease_id') or
            resumed.get('new_final_lease_id')==marker.get('lease_id') or
            resumed.get('prior_source_last_event_hash')!=initial[-1].hash or
            marker.get('source_revision')!=m['source_revision'] or
            resumed.get('source_revision')!=m['source_revision'] or
            final.get('source_revision')!=m['source_revision'] or
            final.get('session_id')!=SESSION or first.get('session_id')!=SESSION or
            resumed.get('session_id')!=SESSION or
            resumed.get('final_model_HTTP_POST_may_follow_never_replay') is not True):
        raise ValueError('Original and final stages did not have distinct verified process/lease sources')
    started=datetime.fromisoformat(marker['started_at'].replace('Z','+00:00'))
    initial_ended=datetime.fromisoformat(first['ended_at'].replace('Z','+00:00'))
    final_started=datetime.fromisoformat(resumed['started_at'].replace('Z','+00:00'))
    final_ended=datetime.fromisoformat(final['ended_at'].replace('Z','+00:00'))
    if not started<initial_ended<final_started<final_ended:
        raise ValueError('Original/F process time order invalid')
    prior=oracle.check(repo,folder,allow_distinct_final_resume_lease=True)
    checks=dict(prior['checks'])
    checks.update({
        'separate_initial_process_deliberately_stopped_after_two_original_read_only_tools':True,
        'initial_original_file_read_and_event_hash_prefix_immutable_after_final':True,
        'distinct_owner_first_and_final_broker_leases_and_OS_processes':True,
        'separate_final_only_resumption_never_repeated_first_model_or_source_tools':True,
    })
    return {**prior,'checks':checks,'passed':sum(checks.values()),'total':len(checks),
            'initial_original_lease_sha256':sha(marker['lease_id'].encode()),
            'fresh_final_lease_sha256':sha(final['lease_id'].encode()),
            'initial_source_prefix_sha256':sha(prefix),
            'separate_original_processes':True,
            'original_cancel_after_tool_count':2,
            'first_stage_elapsed_seconds':first['initial_stage_elapsed_seconds'],
            'fresh_final_stage_elapsed_seconds':final['elapsed_seconds'],
            'status':'verified_first_pass' if all(checks.values()) else 'failed_or_unverified'}


def main()->int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--evidence',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():
        raise ValueError('Independent original verdict already exists; never overwrite')
    verdict=check(a.repo,a.evidence)
    a.out.write_text(json.dumps(verdict,indent=2,sort_keys=True)+'\n')
    print('INDEPENDENT_NATIVE_F_CROSS_PROCESS',json.dumps({k:verdict[k] for k in
          ('status','passed','total','model_request_count','actual_registered_native_tool_calls')},sort_keys=True))
    return 0 if verdict['status']=='verified_first_pass' else 3


if __name__=='__main__':
    raise SystemExit(main())
