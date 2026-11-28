#!/usr/bin/env python3
"""New source-pinned real SWAAG core agent test with native idle-slot admission.

Original model task, source pair, cache-free seed and one-use marker are
distinct from every prior source-audit trial. The existing broker-admitted,
permission-restricted one-use harness and independent AST oracle are reused.
No uncertain earlier model request or tool effect is replayed.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import json
from typing import Iterator

from scripts.demos import nov28_disjoint_completion_oneuse as first

SOURCES = (
    "tests/test_llama_cpp_slot_admission.py",
    "tests/test_model_generation_deadline_classification.py",
)
MISSING = "tests/test_legacy_model_queue_policy_before_nov28_20261126.py"
SCHEMA_ID = "swaag-core-idle-slot-admission-oneuse-v1"
OPTIN = "SWAAG_NOV28_IDLE_SLOT_ADMISSION_ONCE"
SESSION_NAME = "idle-slot-source-checked-real-tool-agent-oneuse"
SEED = 20261202
FIRST_ACTION_DESIRED_TOKENS = 2048
BOUNDED_IDLE_SLOT_WAIT_SECONDS = 75.0
HARD_GENERATION_WALL_SECONDS = 205.0


@contextmanager
def scenario() -> Iterator[None]:
    changes = {
        "SOURCES": SOURCES,
        "MISSING": MISSING,
        "SCHEMA_ID": SCHEMA_ID,
        "OPTIN": OPTIN,
        "SESSION_NAME": SESSION_NAME,
    }
    original = {name: getattr(first, name) for name in changes}
    old_config_addition = first._config_addition
    try:
        for name, value in changes.items():
            setattr(first, name, value)

        def with_admission_gate(original_config: str) -> str:
            result = old_config_addition(original_config)
            substitutions = (
                ('seed = 20261129\n', f'seed = {SEED}\n'),
                ('max_generation_wall_seconds = 160\n',
                 'max_generation_wall_seconds = 205\n'
                 f'llama_cpp_idle_slot_wait_seconds = {BOUNDED_IDLE_SLOT_WAIT_SECONDS}\n'),
                ('\n[runtime]\n',
                 '\n[context]\n'
                 f'initial_action_desired_output_tokens = {FIRST_ACTION_DESIRED_TOKENS}\n'
                 '\n[runtime]\n'),
            )
            for previous, revised in substitutions:
                if result.count(previous) != 1:
                    raise ValueError('Original pinned benchmark model configuration changed unexpectedly')
                result = result.replace(previous, revised, 1)
            return result

        first._config_addition = with_admission_gate
        # The base runner owns the actual prepare/run source checks. Delegate
        # the patch of its constants to the existing qualified first.scenario
        # context and guarantee restoration even after a one-use failure.
        with first.scenario():
            yield
    finally:
        first._config_addition = old_config_addition
        for name, value in original.items():
            setattr(first, name, value)


def _check_gate(repo: Path, folder: Path):
    from scripts.demos import nov28_ast_reliability_oneuse as base
    from swaag.config import load_config
    manifest = base.preflight(repo, folder)
    config = load_config([str(folder / 'config.toml')])
    if (config.model.seed != SEED
        or config.model.llama_cpp_idle_slot_wait_seconds != BOUNDED_IDLE_SLOT_WAIT_SECONDS
        or config.model.max_generation_wall_seconds != HARD_GENERATION_WALL_SECONDS
        or config.context.initial_action_desired_output_tokens != FIRST_ACTION_DESIRED_TOKENS
        or config.runtime.completion_structured_decision_schema is not True
        or config.tools.enabled != ['python_source_structure', 'calculator']
        or config.tools.allow_side_effect_tools is not False):
        raise ValueError('Native idle-slot model/task/tool authority differs from frozen one-use manifest')
    return manifest


def _verify_with_gate(repo: Path, folder: Path) -> dict:
    """Add actual source-event pre-dispatch evidence to independent oracle."""
    result = first.verify(repo, folder)
    source_files = list((folder/'sessions').glob('session_*/complete_history.jsonl'))
    if len(source_files) != 1:
        raise ValueError('One original source session required for independent audit')
    sent=[];observed=[];cancelled=0
    for text in source_files[0].read_text().splitlines():
        if not text.strip():continue
        event=json.loads(text)
        pl=event.get('payload') or {}
        if event.get('type')=='model_request_sent':
            sent.append((pl.get('call_id'), event['sequence'],pl.get('kind')))
        if event.get('type')=='model_backend_activity':
            backend=pl.get('backend_activity') or {}
            if backend.get('admission_phase')=='pre_dispatch_idle_observed':
                observed.append((pl.get('call_id'),event['sequence'],backend))
        if event.get('type')=='model_call_failed' and pl.get('error')=='backend_slot_admission_refused_before_send':
            cancelled+=1
    original_calls={row[0] for row in sent}
    admitted={row[0] for row in observed}
    witnessed=bool(sent and all(row[0] in admitted for row in sent))
    event_order=bool(witnessed and all(
        any(e[0]==c and e[1]>seq and e[2].get('model_http_request_sent') is False
            and e[2].get('request_attribution')=='backend_only'
            for e in observed) for c,seq,_kind in sent))
    result['checks']['every_real_model_request_had_verified_pre_dispatch_idle_sample']=witnessed
    result['checks']['idle_samples_came_after_durable_request_preparation_without_claiming_provider_identity']=event_order
    result['checks']['no_bounded_idle_slot_refusal_during_accepted_task']=cancelled==0
    result['passed']=sum(bool(v) for v in result['checks'].values())
    result['total']=len(result['checks'])
    result['status']='verified_first_pass' if all(result['checks'].values()) else 'failed_or_unverified'
    result['pre_dispatch_evidence_observed_count']=len(observed)
    result['admission_failed_before_provider_send_count']=cancelled
    result['first_action_user_source_pair_unique']=True
    return result


def main(argv: list[str] | None = None) -> int:
    # Reuse the source-pinned, separate prepare / once-only run / independent
    # verifier CLI. The experiment is configured only inside this process.
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,required=True)
    parser.add_argument('--evidence',type=Path,required=True)
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--lease-id',default='')
    parser.add_argument('--max-wall-seconds',type=int,default=1050)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args(argv)
    if sum((args.prepare,args.run,args.verify))!=1:
        parser.error('Choose exactly one of --prepare, --run or --verify')
    if args.verify:
        if args.out is None or args.out.exists():
            parser.error('A fresh nonexistent independent-verdict --out is mandatory')
        with scenario():
            # Verify the previously frozen task without an effectful preflight
            # against a used one-use marker. The independent original-source
            # oracle itself enforces source revision and event-chain integrity.
            verdict=_verify_with_gate(args.repo,args.evidence)
        args.out.write_text(json.dumps(verdict,indent=2)+'\n')
        print('INDEPENDENT_IDLE_SLOT_MODEL_VERDICT',json.dumps({
            'status':verdict['status'],'passed':verdict['passed'],
            'total':verdict['total'],
            'model_requests':verdict['real_model_request_count'],
            'actual_pre_dispatch_evidence':verdict['pre_dispatch_evidence_observed_count']}))
        return 0 if verdict['status']=='verified_first_pass' else 3
    with scenario():
        from scripts.demos import nov28_ast_reliability_oneuse as base
        if args.prepare:
            manifest=base.prepare(args.repo,args.evidence)
            # Verify config and source hashes without beginning inference.
            _check_gate(args.repo,args.evidence)
            print('FROZEN_IDLE_SLOT_ONEUSE_PREPARED_WITHOUT_MODEL',json.dumps({
                'schema':manifest['schema'],'source_revision':manifest['source_revision'],
                'source_paths':list(manifest['sources']),
                'test_counts':[item['test_declarations'] for item in manifest['sources'].values()]}))
            return 0
        if not 90<=args.max_wall_seconds<=1800:
            parser.error('Max allowed one-use child wall is [90,1800] seconds')
        # The base runner rechecks its model/tool authority, broker admission
        # and one-use marker before a model request. We additionally recheck
        # precisely the new admission and output configurations.
        _check_gate(args.repo,args.evidence)
        return base.run(args.repo,args.evidence,args.lease_id,args.max_wall_seconds)


if __name__=='__main__':
    raise SystemExit(main())
