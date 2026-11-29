#!/usr/bin/env python3
"""Offline, non-mutating SWAAG interpreter compatibility preflight.

Run with the SAME Python interpreter that would execute SWAAG. Uses only the
standard library and never imports the agent, opens a model or initializes a
history database. Useful even when optional/site dependencies are broken.
"""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import sqlite3
import sys

MIN_SQLITE = (3, 51, 3)
MIN_PYTHON = (3, 11)


def preflight(source: Path) -> dict:
    python = sys.version_info[:3]
    sqlite = tuple(int(part) for part in sqlite3.sqlite_version.split('.')[:3])
    result = {
        'interpreter': str(Path(sys.executable).resolve()),
        'python': '.'.join(map(str, python)),
        'python_supported': python[:2] >= MIN_PYTHON,
        'sqlite': sqlite3.sqlite_version,
        'sqlite_supported': sqlite >= MIN_SQLITE,
        'source': str(source),
        'source_syntax_supported': False,
        'source_syntax_error': None,
        'telemetry_import_supported': False,
        'telemetry_import_error': None,
    }
    try:
        # Compile without executing or creating __pycache__. The target
        # interpreter's actual parser decides whether its syntax is valid.
        compile(source.read_bytes(), str(source), 'exec')
        result['source_syntax_supported'] = True
    except (OSError, SyntaxError, ValueError) as exc:
        result['source_syntax_error'] = type(exc).__name__ + ': ' + str(exc)[:240]
    try:
        importlib.import_module('opentelemetry.context')
        result['telemetry_import_supported'] = True
    except (ImportError, RuntimeError, OSError) as exc:
        result['telemetry_import_error'] = type(exc).__name__ + ': ' + str(exc)[:240]
    result['compatible'] = all(result[k] for k in (
        'python_supported','sqlite_supported','source_syntax_supported',
        'telemetry_import_supported',
    ))
    result['model_request_sent'] = False
    result['history_modified'] = False
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parents[1]
                        / 'src/swaag/foreground_fast.py')
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    report = preflight(args.source)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        for key in ('python','sqlite','source_syntax_supported','telemetry_import_supported','compatible'):
            print(f'{key}={report[key]}')
        if not report['compatible']:
            print('Use a Python environment with SQLite >= 3.51.3, the declared SWAAG dependencies and valid Python >= 3.11 syntax.')
    return 0 if report['compatible'] else 3


if __name__ == '__main__':
    raise SystemExit(main())
