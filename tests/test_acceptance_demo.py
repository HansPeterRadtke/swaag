import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from acceptance_demo import inspect_history, INPUT


def test_read_calculate_complete_receipts(tmp_path):
    events = [
        ('tool_result', {'tool_name':'read_file', 'output':{'text': INPUT}}),
        ('tool_result', {'tool_name':'calculator', 'output':{'result': 27}}),
        ('completion_evaluated', {'complete': True}),
        ('turn_finished', {'assistant_text':'The total is 27.'}),
    ]
    path = tmp_path / 'complete_history.jsonl'
    path.write_text('\n'.join(json.dumps({'type':kind, 'payload':payload}) for kind,payload in events))
    assert inspect_history(path)['accepted']


def test_incomplete_tool_execution_not_accepted(tmp_path):
    path = tmp_path / 'complete_history.jsonl'
    path.write_text(json.dumps({'type':'tool_result','payload':{'tool_name':'calculator','output':{'result':27}}}))
    assert not inspect_history(path)['accepted']
