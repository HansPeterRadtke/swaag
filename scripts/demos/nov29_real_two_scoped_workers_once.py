#!/usr/bin/env python3
"""One-use source-frozen real model-driven SWAAG WorkerManager trial.

This is a two-worker *controller* delegation, not an assertion that a model
selected subtasks, performed worker-to-worker coordination or emitted native
OpenAI function-call items. One qualified SWAAG model runtime per separate
worker scope, no writing/shell/network tools, exact original Git AST oracle.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from swaag.config import load_config
from swaag.native_broker_agent import verify_shared_broker_admission
from swaag.native_loopback_agent import _broker_private_native_root
from swaag.redaction import redact_for_persistence
from swaag.runtime import AgentRuntime
from swaag.workers import WorkerManager

MODEL = 'qwen3-coder-30b-a3b-instruct-q4-k-m'
SOURCE_PAIR = ('tests/test_delegated_tools.py', 'tests/test_worker_revision_timestamp_collision.py')
ONE_USE = 'SWAAG_REAL_TWO_SCOPED_WORKERS_ONEUSE'
FORMAT = 'swaag-real-dual-worker-exact-source-v1'
SPLIT_FORMAT = 'swaag-real-dual-worker-split-responsibility-v2'
SPLIT_SOURCE_PAIR = ('tests/test_native_tool_protocol.py', 'tests/test_worker_uncertain_model_resume.py')


def _trial(scenario: str) -> tuple[str, tuple[str, str]]:
    if scenario == 'legacy':
        return FORMAT, SOURCE_PAIR
    if scenario == 'split':
        return SPLIT_FORMAT, SPLIT_SOURCE_PAIR
    raise ValueError('Unknown fixed worker trial scenario')


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _record_new(path: Path, record: object) -> None:
    payload = (json.dumps(record, indent=2, sort_keys=True, ensure_ascii=True) + '\n').encode()
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'wb') as out:
        out.write(payload)
        out.flush()
        os.fsync(out.fileno())


def _git(repo: Path, *cmd: str) -> str:
    return subprocess.check_output(['git', '-C', str(repo), *cmd], text=True, timeout=14).strip()


def _source(repo: Path, name: str) -> tuple[bytes, dict]:
    source = repo / name
    if not source.is_file() or source.is_symlink():
        raise ValueError('Original source must be a real ordinary file')
    raw = source.read_bytes()
    if subprocess.check_output(['git', '-C', str(repo), 'show', 'HEAD:' + name], timeout=14) != raw:
        raise ValueError('Original source differs from pinned Git blob')
    if redact_for_persistence(raw.decode('utf8')) != raw.decode('utf8'):
        raise ValueError('Source cannot survive durable history redaction byte-for-byte')
    tree = ast.parse(raw, filename=name)
    tests = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith('test_')]
    if not tests:
        raise ValueError('No independent test declarations for original oracle')
    return raw, {'source_sha256': _sha(raw), 'test_count': len(tests), 'first_test': tests[0]}


def _source_script(repo: Path, name: str) -> tuple[bytes, bool]:
    path=repo/name
    if not path.is_file() or path.is_symlink():
        raise ValueError('Missing exact versioned owner script')
    raw=path.read_bytes()
    if raw!=subprocess.check_output(['git','-C',str(repo),'show','HEAD:'+name],timeout=14):
        raise ValueError('Model runner differs from frozen Git source')
    return raw,True


def _config(evidence: Path, side: str, *, scenario: str = 'legacy') -> str:
    root = evidence / 'worker-scopes' / side
    session = evidence / 'sessions' / side
    logs = evidence / 'logs' / side
    agent = evidence / 'agent-data' / side
    _trial(scenario)
    split_mode = 'max_semantic_responsibilities_per_call = 1\n' if scenario == 'split' else ''
    return f'''# Private ONE-USE model-driven WorkerManager source inspection {side}.
[model]
base_url = "{_broker_private_native_root()}/v1"
completion_endpoint = "/chat/completions"
profile_name = "{MODEL}"
provider_name = "llama.cpp"
{split_mode}context_limit = 262144
remote_context_limit_fallback = 262144
structured_output_mode = "server_schema"
cache_enabled = false
max_retries = 0
seed = 20261130
connect_timeout_seconds = 5
timeout_seconds = 70
structured_timeout_seconds = 90
max_generation_wall_seconds = 120.0
llama_cpp_idle_slot_wait_seconds = 12.0
chat_template_kwargs = {{ enable_thinking = false }}

[runtime]
max_turn_actions = 3
max_validation_recovery_cycles = 1
max_identical_tool_failures = 1
max_completion_rejections = 1
completion_evaluation_enabled = false

[tools]
enabled = ["python_source_structure"]
read_roots = ["{root}"]
allow_stateful_tools = true
allow_side_effect_tools = false
staged_discovery = false

[sessions]
root = "{session}"
write_projections = true

[agent_data]
root = "{agent}"

[logging]
file_path = "{logs / 'operations.jsonl'}"
'''


def _objective(evidence: Path, side: str, basename: str, *, scenario: str = 'legacy') -> str:
    file = evidence / 'worker-scopes' / side / basename
    _trial(scenario)
    if scenario == 'split':
        return (
            f'Inspect the exact permitted Python source file {file} using the registered '
            'python_source_structure tool. Obtain the actual top-level test_* function '
            'count and the name of the first such function. Once those source facts are '
            'available, return only a JSON object with integer count and string first_test '
            'in the terminal user-facing answer. Do not guess or use any other file, '
            'write, shell command, code execution or network operation.'
        )
    return (
        'Inspect the exact supplied Python source using the permitted registered '
        'python_source_structure tool, not guessing or opening other files. '
        f'Target: {file}. Follow the outer SWAAG structured agent-action '
        'schema in all model responses. When finishing, set the action '
        'assistant_message field to a NON-EMPTY string containing ONLY '
        'the JSON object {"count":integer,"first_test":string}. '
        'Do not leave assistant_message empty in a terminal action; '
        'set continue_loop=false only when that string contains the source '
        'facts. The count is the number of top-level test_* functions '
        'actually reported by the source AST tool, and first_test is the '
        'first top-level test_* function name. No writes, code execution, '
        'web or shell commands. Do not infer counts from the filename or '
        'this question; obtain the actual registered tool result.'
    )


def prepare(repo: Path, evidence: Path, *, scenario: str = 'legacy') -> dict:
    trial_format, source_pair = _trial(scenario)
    if not repo.is_absolute() or not repo.is_dir() or repo.is_symlink():
        raise ValueError('Exact ordinary absolute clean Git source required')
    if _git(repo, 'status', '--porcelain'):
        raise ValueError('Source checkout has concurrent dirty work')
    sha = _git(repo, 'rev-parse', 'HEAD')
    if len(sha) != 40:
        raise ValueError('Missing original Git source revision')
    if evidence.exists():
        raise ValueError('Never overwrite an existing original evidence directory')
    evidence.mkdir(mode=0o700, parents=False, exist_ok=False)
    if scenario == 'split':
        (evidence/'dispatch-admissions').mkdir(mode=0o700)
    # The runner itself is part of the exact pinned Git source. A later edit
    # must not be allowed to silently change a one-use model request.
    runner_name='scripts/demos/nov29_real_two_scoped_workers_once.py'
    runner, _runner_facts = _source_script(repo, runner_name)
    verifier, _ = _source_script(repo, 'scripts/demos/verify_nov29_real_two_scoped_workers_once.py')
    sources = {}
    for side, name in zip(('a', 'b'), source_pair):
        content, facts = _source(repo, name)
        scoped = evidence / 'worker-scopes' / side
        scoped.mkdir(parents=True, mode=0o700)
        target = scoped / Path(name).name
        fd = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, 'wb') as f: f.write(content)
        config = _config(evidence, side, scenario=scenario)
        (evidence / 'config').mkdir(mode=0o700, exist_ok=True)
        (evidence / 'sessions' / side).mkdir(mode=0o700, parents=True)
        (evidence / 'logs' / side).mkdir(mode=0o700, parents=True)
        (evidence / 'agent-data' / side).mkdir(mode=0o700, parents=True)
        _record_new(evidence / 'config' / (side + '.json'), {'content': config})
        fd=os.open(evidence/'config'/(side+'.toml'),os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600)
        with os.fdopen(fd,'w') as out:
            out.write(config);out.flush();os.fsync(out.fileno())
        _record_new(evidence / ('objective-' + side + '.json'), {'objective': _objective(evidence, side, target.name, scenario=scenario)})
        sources[side] = {'original_relative_source': name, 'staged_source': str(target), **facts}
    manifest = {'schema':trial_format, 'model':MODEL, 'project':'owner-20261128-swaag-core',
                'git_rev':sha, 'repo':str(repo), 'sources':sources, 'runner_sha256':_sha(runner), 'verifier_sha256':_sha(verifier),
                'expected_combined_count':sum(x['test_count'] for x in sources.values()),
                'controller_scope':'two independent WorkerManager workers explicitly delegated by owner script; NO model-chosen delegation',
                'model_calls_so_far':0, 'marker_absent':True}
    _record_new(evidence / 'manifest.json', manifest)
    return manifest


def check_manifest(repo: Path, evidence: Path, *, scenario: str = 'legacy') -> dict:
    trial_format, source_pair = _trial(scenario)
    manifest = json.loads((evidence / 'manifest.json').read_text())
    if (manifest['schema'] != trial_format or manifest['repo'] != str(repo) or
            manifest.get('model') != MODEL or
            manifest['git_rev'] != _git(repo, 'rev-parse', 'HEAD') or
            _git(repo, 'status', '--porcelain') or set(manifest['sources']) != {'a','b'} or
            tuple(manifest['sources'][side]['original_relative_source'] for side in ('a','b')) != source_pair or
            manifest.get('expected_combined_count') != sum(
                manifest['sources'][side]['test_count'] for side in ('a','b')
            )):
        raise ValueError('Frozen original source or authority changed')
    runner,_=_source_script(repo,'scripts/demos/nov29_real_two_scoped_workers_once.py')
    if _sha(runner)!=manifest.get('runner_sha256'):
        raise ValueError('Original source-bound runner SHA changed')
    verifier,_=_source_script(repo,'scripts/demos/verify_nov29_real_two_scoped_workers_once.py')
    if _sha(verifier)!=manifest.get('verifier_sha256'):
        raise ValueError('Original source-bound independent verifier SHA changed')
    for side, expected in manifest['sources'].items():
        content, facts = _source(repo, expected['original_relative_source'])
        target = Path(expected['staged_source'])
        if (target.is_symlink() or not target.is_file() or target.read_bytes()!=content or
                any(facts[k] != expected[k] for k in facts) or
                not target.resolve().is_relative_to((evidence/'worker-scopes'/side).resolve())):
            raise ValueError('Original source bytes or isolated worker authority changed')
        stored = json.loads((evidence/'config'/(side+'.json')).read_text())['content']
        if stored != _config(evidence, side, scenario=scenario) or (evidence/'config'/(side+'.toml')).read_text()!=stored:
            raise ValueError('Worker source configuration changed')
        if json.loads((evidence/('objective-'+side+'.json')).read_text())['objective'] != _objective(evidence, side, target.name, scenario=scenario):
            raise ValueError('Original worker objective changed')
        # Parse and validate WITHOUT model request or provider connection.
        config = load_config(load_config_paths(stored, evidence, side))
        roots = config.tools.read_roots
        if (roots != [evidence/'worker-scopes'/side] or
                config.tools.allow_side_effect_tools or
                config.tools.enabled != ['python_source_structure'] or
                config.model.max_retries != 0 or
                config.runtime.max_turn_actions != 3 or
                config.runtime.completion_evaluation_enabled is not False or
                (scenario == 'split' and config.model.max_semantic_responsibilities_per_call != 1)):
            raise ValueError('Original worker tool authority changed')
        # No actual session/history writes during the manifest-only check.
    return manifest


def load_config_paths(content: str, evidence: Path, side: str) -> list[str]:
    """Verify the original private configuration WITHOUT writing it."""
    path = evidence / 'config' / (side + '.toml')
    if not path.is_file() or path.is_symlink() or path.read_text()!=content:
        raise ValueError('Existing original configuration differs from frozen source')
    return [str(path)]



def _source_gate_before_next_worker(result: dict, events: list, expected: dict) -> dict:
    """Fail closed on observed task quality BEFORE authorizing another model worker.

    A WorkerManager natural terminal state means the worker has stopped, not
    that the answer satisfies the user's independent fixed Git source facts.
    This is a read-only acceptance gate, never a second tool/model execution.
    """
    def refuse(reason: str) -> dict:
        return {'accepted': False, 'reason': reason}

    if result.get('status') != 'completed':
        return refuse('worker_not_terminal_completed')
    counts = Counter(e.event_type for e in events)
    if (counts['model_request_sent'] < 1 or
            counts['model_request_sent'] != counts['model_response_received'] or
            counts['model_call_failed'] or counts['tool_error']):
        return refuse('incomplete_or_uncertain_original_model_or_tool_effect')
    calls = [e for e in events if e.event_type == 'tool_called']
    tools = [e for e in events if e.event_type == 'tool_result']
    if len(calls) != 1 or len(tools) != 1:
        return refuse('required_single_registered_source_tool_missing')
    call, returned = calls[0].payload, tools[0].payload
    expected_path = str(expected['staged_source'])
    if (call.get('tool_name') != 'python_source_structure' or
            not isinstance(call.get('tool_input'), dict) or
            call['tool_input'].get('path') != expected_path or
            returned.get('tool_name') != 'python_source_structure' or
            returned.get('call_id') != call.get('call_id')):
        return refuse('tool_permission_or_call_result_identity_mismatch')
    output = returned.get('output')
    if not isinstance(output, dict):
        return refuse('source_tool_output_not_structured')
    names = [f.get('name') for f in output.get('top_level_functions', [])
             if isinstance(f, dict) and str(f.get('name', '')).startswith('test_')]
    if (output.get('path') != expected_path or
            output.get('source_sha256') != expected['source_sha256'] or
            output.get('counts', {}).get('top_level_test_functions') != expected['test_count'] or
            not names or names[0] != expected['first_test']):
        return refuse('actual_registered_AST_source_differs_from_Git_oracle')
    for event in events:
        if event.event_type in ('file_read_requested', 'filesystem_read') and (
                event.payload.get('path') != expected_path):
            return refuse('actual_file_read_outside_exact_worker_source')
    if counts['file_read_requested'] != 1 or counts['filesystem_read'] != 1:
        return refuse('actual_file_read_evidence_incomplete')
    try:
        answer = json.loads(result.get('result', ''))
    except (ValueError, TypeError):
        return refuse('worker_final_not_strict_JSON')
    if (not isinstance(answer, dict) or set(answer) != {'count', 'first_test'} or
            type(answer.get('count')) is not int or
            answer['count'] != expected['test_count'] or
            answer.get('first_test') != expected['first_test']):
        return refuse('worker_final_not_exact_independent_source_facts')
    return {'accepted': True, 'reason': 'actual_source_tool_and_final_match_Git_oracle'}


def run_once(repo: Path, evidence: Path, lease: str, *, scenario: str = 'legacy') -> int:
    trial_format, _ = _trial(scenario)
    if os.environ.get(ONE_USE) != '1':
        raise ValueError('Explicit new original model-driving opt-in absent')
    manifest = check_manifest(repo, evidence, scenario=scenario)
    if (evidence / '.original_once_started.json').exists() or (evidence / 'result.json').exists():
        raise ValueError('Original model job previously started; never automatically replay')
    configs = {s:load_config(load_config_paths(json.loads((evidence/'config'/(s+'.json')).read_text())['content'], evidence, s))
               for s in ('a','b')}
    runtimes = {s:AgentRuntime(configs[s]) for s in ('a','b')}
    for side,runtime in runtimes.items():
        if runtime.config.model.profile_name != MODEL:
            raise ValueError('Model profile changed')
        if runtime.config.model.max_retries != 0 or runtime.config.tools.allow_side_effect_tools:
            raise ValueError('Bounded/no-retry and no side-effects are required')
    from swaag.native_broker_agent import verify_shared_broker_admission
    if scenario == 'split':
        from swaag.model import LlamaCppClient, ModelBackendSlotAdmissionError
        from swaag.native_tool_protocol import NativeToolCallProtocolError
        # Require current broker and exchange authority at *every* real
        # generation, after the transport's independent bounded idle wait.
        # No model request may slip through merely because the first was admitted.
        admission_dir=evidence/'dispatch-admissions'
        if not admission_dir.is_dir() or admission_dir.is_symlink() or any(admission_dir.iterdir()):
            raise ValueError('Fresh private admission journal required for split trial')
        admitted_counts={'a':0,'b':0}
        for side, runtime in runtimes.items():
            if type(runtime.client) is not LlamaCppClient:
                raise ValueError('Exact first-party model client required for split trial')
            def admission(cancel_check, runtime=runtime, side=side):
                if not callable(cancel_check):
                    raise ModelBackendSlotAdmissionError('Missing current cancellation authority; model HTTP request was NOT sent')
                try:
                    approved=verify_shared_broker_admission(runtime, lease_id=lease,
                        cancel_check=cancel_check, require_idle=True)
                except NativeToolCallProtocolError as exc:
                    raise ModelBackendSlotAdmissionError(str(exc) + '; model HTTP request was NOT sent') from exc
                ordinal=admitted_counts[side]+1
                _record_new(admission_dir/f'{side}-{ordinal:03d}.json',{
                    'side':side,'ordinal':ordinal,'lease':approved.lease_id,
                    'model':approved.model_alias,'verified_at':approved.verified_at,
                    'owner':approved.owner,'idle_slot_observed':True,
                    'provider_post_not_yet_sent':True})
                admitted_counts[side]=ordinal
            runtime.client.before_completion_dispatch = admission
    verify_shared_broker_admission(runtimes['a'],lease_id=lease,cancel_check=lambda:False,require_idle=True)
    _record_new(evidence / '.original_once_started.json', {
        'lease':lease, 'started_at':datetime.now(timezone.utc).isoformat(),
        'pid':os.getpid(),'git_rev':manifest['git_rev'],
        'initial_provider_effect_may_follow':True,'no_replay':True})
    results={};started=time.monotonic()
    for side in ('a','b'):
        path=Path(manifest['sources'][side]['staged_source'])
        name='source-'+side+'-independent-worker'
        mgr=WorkerManager(runtimes[side],max_workers=1,model_key=MODEL)
        worker=mgr.create(_objective(evidence,side,path.name,scenario=scenario),name=name,
                          completion_mode='natural')
        result={'worker_id':worker.worker_id,'session_id':worker.session_id,
                'original_source':manifest['sources'][side]['original_relative_source'],
                'start_time':datetime.now(timezone.utc).isoformat()}
        began=time.monotonic()
        try:
            mgr.start(worker.worker_id)
            terminal=mgr.wait(worker.worker_id,timeout_seconds=265)
            result.update({'status':terminal.status,'result':terminal.result,
                           'error':terminal.error})
        except Exception as exc:
            result.update({'status':'failed_or_uncertain','error_type':type(exc).__name__,
                           'no_replay':True})
        finally:
            result['elapsed_seconds']=round(time.monotonic()-began,3)
            result['ended_at']=datetime.now(timezone.utc).isoformat()
            # A timeout must NOT become an unbounded orphan producer. Only
            # ask worker to cancel if still active; do not issue another model POST.
            if result.get('status')=='failed_or_uncertain':
                try: mgr.cancel(worker.worker_id,reason='bounded one-use task ended')
                except Exception:pass
            mgr.shutdown(wait=True)
            events=runtimes[side].history.read_history(worker.session_id)
            result['history_event_counts']=dict(Counter(e.event_type for e in events))
            result['last_history_hash']=events[-1].hash if events else None
            result['history_event_count']=len(events)
            result['source_gate'] = _source_gate_before_next_worker(
                result, events, manifest['sources'][side]
            )
            _record_new(evidence / ('result-'+side+'.json'),result)
        results[side]=result
        print('ORIGINAL_REAL_WORKER_RESULT',side,{
            'status':result.get('status'),'duration':result['elapsed_seconds'],
            'model_requests':result['history_event_counts'].get('model_request_sent',0),
            'actual_tool_calls':result['history_event_counts'].get('tool_called',0),
            'source_acceptance':result['source_gate']['accepted'],
            'source_reason':result['source_gate']['reason']},flush=True)
        if result.get('status')!='completed' or result['source_gate']['accepted'] is not True:
            # A worker may have reached a *terminal failed* state after an
            # uncertain model POST; a bounded exception is not its only
            # failure form. Preserve the original and do not launch the next
            # worker's model request before explicit review. Distinct tasks
            # do not imply permission to compound unknown provider effects.
            break
    _record_new(evidence / 'result.json',{'schema':trial_format,'first_original_started':True,
      'run_elapsed_seconds':round(time.monotonic()-started,3), 'workers':results,
      'never_retry_original':True,'model_roles_native_function_items_unverified':True})
    return 0 if len(results)==2 and all(
        v['status']=='completed' and v['source_gate']['accepted'] is True
        for v in results.values()
    ) else 3


def main() -> int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',required=True,type=Path)
    p.add_argument('--evidence',required=True,type=Path)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--prepare',action='store_true')
    g.add_argument('--run-once',action='store_true')
    p.add_argument('--lease',default='')
    p.add_argument('--scenario',choices=('legacy','split'),default='legacy')
    a=p.parse_args()
    if a.prepare:
        m=prepare(a.repo,a.evidence,scenario=a.scenario)
        print('NEW_TWO_SCOPED_WORKER_ORIGINAL_PREPARED',m['git_rev'],m['expected_combined_count'])
        return 0
    return run_once(a.repo,a.evidence,a.lease,scenario=a.scenario)


if __name__=='__main__':
    raise SystemExit(main())
