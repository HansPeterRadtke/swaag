from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from scripts.check_swaag_environment import preflight


def test_runtime_preflight_validates_actual_current_source_without_model_or_database():
    report = preflight(Path('src/swaag/foreground_fast.py'))
    assert report['source_syntax_supported'] is True
    assert report['source_syntax_error'] is None
    assert report['python_supported'] is True
    assert report['model_request_sent'] is False
    assert report['history_modified'] is False
    assert report['sqlite_supported'] is (tuple(map(int,report['sqlite'].split('.'))) >= (3,51,3))


def test_runtime_preflight_reports_a_real_python_parse_error(tmp_path):
    invalid = tmp_path / 'invalid.py'
    invalid.write_text('def invalid(:\n')
    report = preflight(invalid)
    assert report['source_syntax_supported'] is False
    assert report['source_syntax_error'].startswith('SyntaxError:')
    assert report['compatible'] is False


def test_runtime_preflight_cli_json_is_machine_readable_without_agent_start():
    proc = subprocess.run([sys.executable, 'scripts/check_swaag_environment.py', '--json'],
                          capture_output=True, text=True, timeout=10)
    data = json.loads(proc.stdout)
    assert proc.returncode == (0 if data['compatible'] else 3)
    assert 'python' in data and 'sqlite' in data
    assert data['model_request_sent'] is False
    assert data['history_modified'] is False
