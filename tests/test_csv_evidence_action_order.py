"""Regression: a hash-valid selected action cannot precede its model response."""
import json
from pathlib import Path

import pytest

from swaag.events import compute_event_hash
from scripts.demos.verify_autonomous_csv_evidence import verify


EVIDENCE = Path('/data/var/swaag/dev-vm-20261218/evidence/csv-autonomous-20261224b/acceptance')


def test_selected_action_requires_prior_fresh_response(tmp_path):
    if not (EVIDENCE / 'complete_history.jsonl').is_file():
        pytest.skip('private acceptance evidence not installed on this host')
    original = [json.loads(s) for s in (EVIDENCE / 'complete_history.jsonl').read_text().splitlines() if s.strip()]
    assert verify(EVIDENCE / 'input.csv', EVIDENCE / 'summary.csv', EVIDENCE / 'complete_history.jsonl')['accepted']
    response_index = next(i for i, row in enumerate(original) if row['type'] == 'model_response_received')
    assert original[response_index + 1]['type'] == 'agent_action_selected'
    original[response_index], original[response_index + 1] = original[response_index + 1], original[response_index]
    previous_hash = None
    for i, row in enumerate(original, 1):
        row['sequence'] = i
        row['prev_hash'] = previous_hash
        row['hash'] = compute_event_hash(row)
        previous_hash = row['hash']
    history = tmp_path / 'history.jsonl'
    history.write_text(''.join(json.dumps(row) + '\n' for row in original))
    with pytest.raises(ValueError, match='action not preceded by a fresh model response'):
        verify(EVIDENCE / 'input.csv', EVIDENCE / 'summary.csv', history)


def test_last_completion_verdict_must_be_true(tmp_path):
    """A later failed verdict must supersede an earlier successful verdict."""
    if not (EVIDENCE / 'complete_history.jsonl').is_file():
        pytest.skip('private acceptance evidence not installed on this host')
    from copy import deepcopy

    original = [json.loads(s) for s in (EVIDENCE / 'complete_history.jsonl').read_text().splitlines() if s.strip()]
    completion_index = next(i for i, row in enumerate(original) if row['type'] == 'completion_evaluated')
    later_failure = deepcopy(original[completion_index])
    later_failure['payload']['complete'] = False
    original.insert(completion_index + 1, later_failure)
    previous_hash = None
    for i, row in enumerate(original, 1):
        row['sequence'] = i
        row['prev_hash'] = previous_hash
        row['hash'] = compute_event_hash(row)
        previous_hash = row['hash']
    history = tmp_path / 'history.jsonl'
    history.write_text(''.join(json.dumps(row) + '\n' for row in original))
    with pytest.raises(ValueError, match='no final successful completion evaluation'):
        verify(EVIDENCE / 'input.csv', EVIDENCE / 'summary.csv', history)


def test_model_inference_after_completion_is_rejected(tmp_path):
    """The last completion verdict must not authorize later model work."""
    if not (EVIDENCE / 'complete_history.jsonl').is_file():
        pytest.skip('private acceptance evidence not installed on this host')
    from copy import deepcopy

    original = [json.loads(s) for s in (EVIDENCE / 'complete_history.jsonl').read_text().splitlines() if s.strip()]
    assert verify(EVIDENCE / 'input.csv', EVIDENCE / 'summary.csv', EVIDENCE / 'complete_history.jsonl')['accepted']
    completion_index = next(i for i, row in enumerate(original) if row['type'] == 'completion_evaluated')
    request = deepcopy(next(row for row in original if row['type'] == 'model_request_sent'))
    response = deepcopy(next(row for row in original if row['type'] == 'model_response_received'))
    request['payload']['call_id'] = 'post_completion_forged'
    response['payload']['call_id'] = 'post_completion_forged'
    original[completion_index + 1:completion_index + 1] = [request, response]
    previous_hash = None
    for i, row in enumerate(original, 1):
        row['sequence'] = i
        row['prev_hash'] = previous_hash
        row['hash'] = compute_event_hash(row)
        previous_hash = row['hash']
    history = tmp_path / 'history.jsonl'
    history.write_text(''.join(json.dumps(row) + '\n' for row in original))
    with pytest.raises(ValueError, match='model inference occurred after final completion verdict'):
        verify(EVIDENCE / 'input.csv', EVIDENCE / 'summary.csv', history)
