import json
from scripts.analyze_core_q4_latency import summarize


def test_latency_summary_uses_only_numeric_evidence(tmp_path):
    p = tmp_path / 'history.jsonl'
    p.write_text('\n'.join([
        json.dumps({'type': 'model_response_received', 'sequence': 7, 'payload': {
            'kind': 'action', 'completion': {'elapsed_seconds': 44.2,
            'first_token_seconds': 37.2, 'completion_tokens': 90,
            'prompt_tokens': 1200, 'raw_response': {'timings': {
                'prompt_ms': 13000, 'predicted_ms': 7000},
                'core_q4_transport_observation': {'headers_seconds': 24.0},
                'secret': 'DO_NOT_PRINT'}}}}),
        json.dumps({'type': 'message_added', 'payload': {'content': 'PRIVATE'}}),
        '{bad json',
    ]) + '\n')
    result = summarize(p)
    assert result['model_call_count'] == 1
    assert result['malformed_or_incomplete_events'] == 1
    assert result['model_calls'][0]['headers_seconds'] == 24.0
    assert result['model_calls'][0]['provider_prompt_seconds'] == 13.0
    assert 'DO_NOT_PRINT' not in json.dumps(result)
    assert 'PRIVATE' not in json.dumps(result)
