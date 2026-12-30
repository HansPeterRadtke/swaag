"""Broker-controlled, isolated, reproducible multi-step SWAAG acceptance.

Use the installed SWAAG Core-Q4 entrypoint, which obtains its own authorized
resource booking. Do not separately prebook Q4. Every invocation creates a
fresh session and workspace; never automatically replay an uncertain effect.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import uuid


INPUT = "North 7\nSouth 9\nWest 11\n"
GUARD = "preserve this file\n"
PROMPT = ("Read regions.txt and use the calculator to add the three regional "
          "numbers. Report the exact total. Do not modify any files.")


def inspect_history(path: Path) -> dict:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    tools = [(row['payload']['tool_name'], row['payload'].get('output'))
             for row in rows if row['type'] == 'tool_result']
    read_ok = any(name == 'read_file' and isinstance(output, dict)
                  and output.get('text') == INPUT for name, output in tools)
    calc_ok = any(name == 'calculator' and isinstance(output, dict)
                  and output.get('result') == 27 for name, output in tools)
    complete = any(row['type'] == 'completion_evaluated'
                   and row['payload'].get('complete') is True for row in rows)
    finished = [row['payload'].get('assistant_text', '') for row in rows
                if row['type'] == 'turn_finished']
    answer_ok = bool(finished and '27' in finished[-1])
    return {'read_verified': read_ok, 'calculation_verified': calc_ok,
            'completion_verified': complete, 'answer_verified': answer_ok,
            'turn_finished': bool(finished),
            'accepted': read_ok and calc_ok and complete and answer_ok,
            'events': len(rows)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence-root', required=True, type=Path)
    parser.add_argument('--session-root', required=True, type=Path)
    parser.add_argument('--timeout-seconds', type=int, default=420)
    parser.add_argument('--run', action='store_true', help='Explicitly authorize one new broker-controlled isolated run')
    args = parser.parse_args()
    if not args.run:
        parser.error('No model action performed. Supply --run to create a fresh isolated session.')
    if args.timeout_seconds < 300:
        parser.error('timeout must be at least 300 seconds to allow independent completion checks')
    run_id = 'swaag-repro-' + uuid.uuid4().hex[:16]
    work = args.evidence_root / run_id
    work.mkdir(parents=True, mode=0o700, exist_ok=False)
    (work / 'regions.txt').write_text(INPUT)
    (work / 'guard.txt').write_text(GUARD)
    log = args.evidence_root / (run_id + '.cli.log')
    command = [sys.executable, '-m', 'swaag.core_q4', 'ask', '--root', str(work),
               '--session', run_id, PROMPT]
    started = time.monotonic()
    try:
        with log.open('wb') as output:
            result = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT,
                                    timeout=args.timeout_seconds, check=False)
        code = result.returncode
    except subprocess.TimeoutExpired:
        code = 124  # No replay; exact booking state must be reconciled separately.
    elapsed = time.monotonic() - started
    histories = list(args.session_root.glob('session_*/complete_history.jsonl'))
    matching = []
    for path in histories:
        try:
            rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            if any(row['type'] == 'session_created'
                   and row.get('payload', {}).get('session_name') == run_id for row in rows):
                matching.append(path)
        except (OSError, ValueError):
            continue
    if len(matching) != 1:
        verification = {'accepted': False, 'reason': 'exact session trace not uniquely located'}
    else:
        verification = inspect_history(matching[0])
    verification['guard_unchanged'] = (work / 'guard.txt').read_text() == GUARD
    verification['source_unchanged'] = (work / 'regions.txt').read_text() == INPUT
    verification['accepted'] = bool(verification['accepted'] and verification['guard_unchanged']
                                     and verification['source_unchanged'])
    receipt = {'run_id': run_id, 'command_exit_code': code,
               'wall_seconds': round(elapsed, 3), 'verification': verification,
               'log_path': str(log),
               'trace_path': str(matching[0]) if len(matching) == 1 else None,
               'input_sha256': hashlib.sha256(INPUT.encode()).hexdigest()}
    receipt_path = args.evidence_root / (run_id + '.receipt.json')
    receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))
    return 0 if verification['accepted'] and code == 0 else 1


if __name__ == '__main__':
    raise SystemExit(main())
