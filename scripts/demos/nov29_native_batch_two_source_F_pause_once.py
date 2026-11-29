#!/usr/bin/env python3
"""Original F: intentionally stop after two real native source tools; later final ONLY.

This is a distinct source-pinned two-stage task, not a replay of B/C/D/E.
A process MUST exit after the first provider response and both real reads;
the final requires a separate fresh owner lease and fresh OS process.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

from scripts.demos import nov29_native_batch_two_source_C_once as base
from scripts.demos.nov29_native_broker_original_oneuse import MODEL, sha, json_new
from swaag.config import load_config
from swaag.native_batch_source_agent import (
    execute_brokered_native_two_source_batch_once,
    resume_brokered_native_two_source_batch_final_only,
)
from swaag.native_broker_agent import verify_shared_broker_admission
from swaag.native_loopback_agent import _broker_private_native_root
from swaag.native_recovery_status import inspect_native_batch_final_resume_source
from swaag.native_tool_protocol import NativeToolCallProtocolError
from swaag.runtime import AgentRuntime
from swaag.tools.builtin import PythonSourceStructureTool
from swaag.redaction import redact_for_persistence

FIRST = 'tests/test_workers.py'
SECOND = 'tests/test_history_goal_reuse.py'
FILES = (FIRST, SECOND)
SCHEMA = 'swaag-native-two-source-original-F-cross-process-cancel-v1'
SESSION = 'owner-swaag-native-original-F-workers-goal-history-controlled-cancel-20261129'
FIRST_OPT_IN = 'SWAAG_NATIVE_BATCH_F_FIRST_ORIGINAL_ONCE'
FINAL_OPT_IN = 'SWAAG_NATIVE_BATCH_F_FINAL_ONLY_NEW_OWNER_LEASE'
_READY = False


def configure_F() -> None:
    global _READY
    if _READY:
        return
    assert base.SCHEMA == 'swaag-native-two-source-single-provider-response-new-original-C-v1'
    assert base.FILES == ('tests/test_native_batch_source_agent.py', 'tests/test_native_tool_protocol.py')
    old = set(base.FILES)
    base.SCHEMA = SCHEMA
    base.SESSION = SESSION
    base.FIRST, base.SECOND, base.FILES = FIRST, SECOND, FILES
    base.SOURCES = tuple(x for x in base.SOURCES if x not in old) + (
        'src/swaag/native_recovery_status.py',
        'src/swaag/session_lock.py',
        'src/swaag/tools/builtin.py',
        'src/swaag/redaction.py',
        'scripts/demos/nov29_native_broker_original_oneuse.py',
        'scripts/demos/nov29_native_batch_two_source_F_pause_once.py',
        'scripts/demos/verify_nov29_native_batch_two_source_F_pause_once.py',
        'tests/test_nov29_native_batch_two_source_F_pause_once.py',
        FIRST, SECOND,
    )
    base.OPT_IN = FIRST_OPT_IN
    _READY = True


def _check_exact_persistable_source_text(repo: Path) -> None:
    # A source read whose stored text would be redacted loses its bytewise
    # provenance. Never disable redaction, leak raw credentials, or present a
    # partially source-verified cancellation/reconnect demo as accepted.
    # Refuse this special original BEFORE any model/tool effect instead.
    for name in FILES:
        content = (repo / name).read_text(encoding='utf-8')
        if redact_for_persistence(content) != content:
            raise ValueError('This source would be redacted in durable history; require another exact original source')


def prepare(repo: Path, folder: Path) -> dict:
    configure_F()
    _check_exact_persistable_source_text(repo)
    original = base.prepare(repo, folder)
    assert original['schema'] == SCHEMA
    return original


def _freeze_check(repo: Path, folder: Path) -> dict:
    configure_F()
    if (not repo.is_absolute() or not folder.is_absolute() or
            folder.is_symlink() or not folder.is_dir()):
        raise ValueError('Exact original source and private folder required')
    m = json.loads((folder / 'manifest.json').read_text())
    _check_exact_persistable_source_text(repo)
    revision, hashes, oracle = base.source_snapshot(repo)
    if (m.get('schema') != SCHEMA or m.get('source_repo') != str(repo) or
            m.get('source_revision') != revision or
            m.get('source_sha256') != hashes or m.get('oracle') != oracle or
            m.get('expected_total_count') != sum(x['test_count'] for x in oracle.values()) or
            m.get('first_source') != str(repo / FIRST) or
            m.get('second_source') != str(repo / SECOND) or
            m.get('original_user_sha256') != sha((folder / 'task.txt').read_bytes()) or
            (folder / 'task.txt').read_text() != base.task(repo) or
            m.get('config_sha256') != sha((folder / 'config.toml').read_bytes()) or
            (folder / 'config.toml').read_text() != base.config_text(repo, folder) or
            m.get('native_tool_schema_sha256') !=
                sha(json.dumps(PythonSourceStructureTool.input_schema, sort_keys=True).encode()) or
            m.get('model') != MODEL or
            m.get('model_url') != _broker_private_native_root() + '/v1'):
        raise ValueError('Original F source, model, config or user authority changed')
    config = load_config([str(folder / 'config.toml')])
    if (config.tools.enabled != ['python_source_structure'] or
            not config.tools.allow_stateful_tools or
            config.tools.allow_side_effect_tools or config.tools.read_roots != [repo] or
            config.model.max_retries != 0):
        raise ValueError('Original F tool or model permissions changed')
    return m


def _session_events(runtime: AgentRuntime) -> tuple[list, Counter, Path, bytes]:
    rows = runtime.history.read_history(SESSION)
    counts = Counter(e.event_type for e in rows)
    files = list(runtime.config.sessions.root.glob('*/complete_history.jsonl'))
    if len(files) != 1 or files[0].is_symlink() or files[0].stat().st_size > 60_000_000:
        raise ValueError('Exactly one bounded original session journal required')
    return rows, counts, files[0], files[0].read_bytes()


def run_first_once(repo: Path, folder: Path, lease_id: str) -> int:
    configure_F()
    m = base.verify_preflight(repo, folder)
    if os.environ.get(FIRST_OPT_IN) != '1':
        raise ValueError('Distinct F first-model explicit owner one-use opt-in absent')
    runtime = AgentRuntime(load_config([str(folder / 'config.toml')]))
    permit = verify_shared_broker_admission(runtime, lease_id=lease_id,
                                            cancel_check=lambda: False, require_idle=True)
    json_new(folder / '.original_one_use_started.json', {
        'source_revision': m['source_revision'],
        'source_manifest_sha256': sha((folder / 'manifest.json').read_bytes()),
        'owner': permit.owner, 'model_alias': permit.model_alias,
        'lease_id': lease_id, 'new_original_oneuse_before_provider_POST': True,
        'original_process_pid': os.getpid(),
        'started_at': datetime.now(timezone.utc).isoformat(),
    })
    control = {'cancel_triggered_after_two_real_results': False}
    started = time.monotonic()
    error = None
    try:
        state = runtime.create_or_load_session(SESSION)
        def cancel_after_two_original_tool_results() -> bool:
            rows = runtime.history.read_history(state.session_id)
            completed = sum(e.event_type == 'tool_result' for e in rows)
            if completed >= 2:
                control['cancel_triggered_after_two_real_results'] = True
                return True
            return False
        try:
            execute_brokered_native_two_source_batch_once(
                runtime, session_id=state.session_id,
                user_request=(folder / 'task.txt').read_text(),
                first_source_path=m['first_source'], second_source_path=m['second_source'],
                lease_id=lease_id, cancel_check=cancel_after_two_original_tool_results,
                explicit_native_batch_opt_in=True,
                max_tool_tokens=512, max_final_tokens=384,
            )
        except NativeToolCallProtocolError as exc:
            error = type(exc).__name__
        else:
            error = 'unexpected_complete_without_required_cancel'
    except Exception as exc:
        error = type(exc).__name__
    success = False
    result = {'project': 'owner-20261128-swaag-core', 'source_revision': m['source_revision'],
              'session_id': SESSION, 'original_first_lease_id': lease_id,
              'first_process_pid': os.getpid(), 'error_type': error,
              'cancel_after_two_tool_results_observed': control['cancel_triggered_after_two_real_results'],
              'first_model_request_not_replayable': True}
    try:
        rows, counts, journal, raw = _session_events(runtime)
        status = inspect_native_batch_final_resume_source(runtime, SESSION)
        success = (control['cancel_triggered_after_two_real_results'] and
                   error == 'NativeToolCallProtocolError' and
                   counts['model_request_sent'] == counts['model_response_received'] == 1 and
                   counts['tool_called'] == counts['tool_result'] == 2 and
                   counts['filesystem_read'] == counts['file_read_requested'] == 2 and
                   counts['turn_finished'] == counts['model_call_failed'] == 0 and
                   not counts['tool_error'] and rows[-1].event_type == 'tool_result' and
                   status['source_eligible'] is True and
                   status['registered_tool_result_count'] == 2)
        result.update({'original_event_count': len(rows),
                       'original_source_last_event_hash': rows[-1].hash,
                       'original_source_journal_prefix_sha256': sha(raw),
                       'original_source_journal_prefix_bytes': len(raw),
                       'original_source_event_counts': dict(counts),
                       'read_only_final_source_eligible': status['source_eligible']})
    except Exception as exc:
        result['source_verification_error_type'] = type(exc).__name__
    result.update({'status': ('two_real_source_tools_completed_final_unsent'
                               if success else 'failed_or_unverified'),
                   'initial_stage_elapsed_seconds': round(time.monotonic() - started, 3),
                   'ended_at': datetime.now(timezone.utc).isoformat()})
    json_new(folder / 'initial-stage-result.json', result)
    print('NEW_QWEN_NATIVE_BATCH_F_CONTROLLED_FIRST_STAGE', json.dumps({
        key: result.get(key) for key in ('status', 'error_type', 'initial_stage_elapsed_seconds',
                                       'original_source_event_counts')}, sort_keys=True))
    return 0 if success else 3


def _check_stage1_for_final(repo: Path, folder: Path) -> tuple[dict, dict]:
    m = _freeze_check(repo, folder)
    if (not (folder / '.original_one_use_started.json').is_file() or
            not (folder / 'initial-stage-result.json').is_file() or
            (folder / 'result.json').exists() or
            (folder / '.final_once_started.json').exists()):
        raise ValueError('Original F first stage missing or final already attempted; never replay')
    stage1 = json.loads((folder / 'initial-stage-result.json').read_text())
    marker = json.loads((folder / '.original_one_use_started.json').read_text())
    if (stage1.get('status') != 'two_real_source_tools_completed_final_unsent' or
            stage1.get('source_revision') != m['source_revision'] or
            marker.get('source_revision') != m['source_revision'] or
            marker.get('source_manifest_sha256') != sha((folder / 'manifest.json').read_bytes()) or
            stage1.get('original_first_lease_id') != marker.get('lease_id') or
            stage1.get('first_process_pid') != marker.get('original_process_pid') or
            stage1.get('first_process_pid') == os.getpid() or
            stage1.get('session_id') != SESSION or
            stage1.get('read_only_final_source_eligible') is not True):
        raise ValueError('First original completion source or cross-process authority invalid')
    runtime = AgentRuntime(load_config([str(folder / 'config.toml')]))
    status = inspect_native_batch_final_resume_source(runtime, SESSION)
    rows, counts, journal, raw = _session_events(runtime)
    if (status['source_eligible'] is not True or
            status['last_source_event_hash'] != stage1['original_source_last_event_hash'] or
            counts['model_request_sent'] != counts['model_response_received'] or
            counts['model_request_sent'] != 1 or
            counts['tool_called'] != counts['tool_result'] or counts['tool_called'] != 2 or
            stage1['original_source_journal_prefix_bytes'] != len(raw) or
            stage1['original_source_journal_prefix_sha256'] != sha(raw)):
        raise ValueError('Original two source results or session journal changed before final')
    return m, stage1


def resume_final_once(repo: Path, folder: Path, lease_id: str) -> int:
    configure_F()
    m, stage1 = _check_stage1_for_final(repo, folder)
    if os.environ.get(FINAL_OPT_IN) != '1':
        raise ValueError('Separate fresh explicit owner final-only continuation opt-in absent')
    if lease_id == stage1['original_first_lease_id']:
        raise ValueError('A NEW broker lease is necessary for a separate original final process')
    runtime = AgentRuntime(load_config([str(folder / 'config.toml')]))
    verify_shared_broker_admission(runtime, lease_id=lease_id,
                                   cancel_check=lambda: False, require_idle=True)
    json_new(folder / '.final_once_started.json', {
        'source_revision': m['source_revision'], 'session_id': SESSION,
        'new_final_lease_id': lease_id,
        'original_first_lease_id': stage1['original_first_lease_id'],
        'fresh_final_process_pid': os.getpid(),
        'prior_source_last_event_hash': stage1['original_source_last_event_hash'],
        'final_model_HTTP_POST_may_follow_never_replay': True,
        'started_at': datetime.now(timezone.utc).isoformat(),
    })
    started = time.monotonic()
    result = {'project': 'owner-20261128-swaag-core',
              'source_revision': m['source_revision'], 'session_id': SESSION,
              'lease_id': lease_id, 'original_first_lease_id': stage1['original_first_lease_id'],
              'initial_stage_process_pid': stage1['first_process_pid'],
              'final_stage_process_pid': os.getpid(), 'model_alias': MODEL,
              'no_retry_of_uncertain_original_effect': True,
              'status': 'failed_or_unverified'}
    try:
        finished = resume_brokered_native_two_source_batch_final_only(
            runtime, session_id=SESSION, first_source_path=m['first_source'],
            second_source_path=m['second_source'], lease_id=lease_id,
            cancel_check=lambda: False, explicit_native_batch_final_resume_opt_in=True,
            max_final_tokens=384,
        )
        result.update({'status': 'real_model_complete_pending_independent_verification',
                       'provider_native_call_ids_sha256': list(finished.actual_provider_function_id_hashes),
                       'real_registered_tool_result_hashes': list(finished.original_source_result_event_hashes),
                       'first_model_provider_response_event_hash': finished.original_first_provider_response_event_hash,
                       'final_model_provider_response_event_hash': finished.final_provider_response_event_hash,
                       'final_assistant_sha256': sha(finished.final_assistant_text.encode())})
    except Exception as exc:
        result.update({'error_type': type(exc).__name__, 'error_text': str(exc)[:200],
                       'uncertain_final_provider_effect_not_retried': True})
    finally:
        result['elapsed_seconds'] = round(time.monotonic() - started, 3)
        result['initial_stage_elapsed_seconds'] = stage1['initial_stage_elapsed_seconds']
        result['ended_at'] = datetime.now(timezone.utc).isoformat()
        try:
            rows, counts, journal, raw = _session_events(runtime)
            original_bytes = journal.read_bytes()[:stage1['original_source_journal_prefix_bytes']]
            result['source_prefix_intact'] = (
                sha(original_bytes) == stage1['original_source_journal_prefix_sha256'])
            result['source_event_counts'] = dict(counts)
            result['source_last_event_hash'] = rows[-1].hash if rows else None
        except Exception as exc:
            result['source_readback_error_type'] = type(exc).__name__
        json_new(folder / 'result.json', result)
    print('NEW_QWEN_NATIVE_BATCH_F_FRESH_PROCESS_FINAL', json.dumps({
        k: result.get(k) for k in ('status','elapsed_seconds','source_prefix_intact','source_event_counts')},
        sort_keys=True))
    return 0 if result['status']=='real_model_complete_pending_independent_verification' and result.get('source_prefix_intact') else 3


def main() -> int:
    configure_F()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',required=True,type=Path)
    p.add_argument('--evidence',required=True,type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--prepare',action='store_true')
    g.add_argument('--run-first',action='store_true')
    g.add_argument('--resume-final',action='store_true')
    p.add_argument('--lease-id',default='')
    a = p.parse_args()
    if a.prepare:
        original = prepare(a.repo, a.evidence)
        print('F_NEW_ORIGINAL_PREPARED_NO_PROVIDER_EFFECT',json.dumps({
            'source_revision':original['source_revision'],
            'expected_total_count':original['expected_total_count'],
            'source_files':list(original['oracle'])}))
        return 0
    if a.run_first:
        return run_first_once(a.repo,a.evidence,a.lease_id)
    return resume_final_once(a.repo,a.evidence,a.lease_id)


if __name__ == '__main__':
    raise SystemExit(main())
