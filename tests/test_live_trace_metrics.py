from pathlib import Path
import sys
import json
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from live_trace_metrics import measure


def event(sequence, kind, when, payload=None):
    return dict(sequence=sequence, session_id="session_fixture", type=kind, timestamp=when, payload=payload or {})


def test_trace_metrics_accepts_real_receipts_without_exposing_payload(tmp_path):
    rows = [
        event(1, "session_created", "2026-01-01T00:00:00+00:00"),
        event(2, "inference_request_started", "2026-01-01T00:00:01+00:00", {"call_id":"a", "kind":"action_tool_call"}),
        event(3, "inference_request_finished", "2026-01-01T00:00:03+00:00", {"call_id":"a", "kind":"action_tool_call"}),
        event(4, "tool_result", "2026-01-01T00:00:04+00:00", {"tool_name":"read_file", "output":{"secret":"private"}}),
        event(5, "completion_evaluated", "2026-01-01T00:00:05+00:00", {"complete":True}),
        event(6, "turn_finished", "2026-01-01T00:00:06+00:00", {"assistant_text":"secret"}),
    ]
    p = tmp_path / "history.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in rows))
    result = measure(p)
    assert result["accepted"] and result["model_inference_wall_seconds_sum"] == 2
    assert result["tool_result_names"] == ["read_file"]
    assert "private" not in json.dumps(result) and "secret" not in json.dumps(result)


def test_trace_metrics_rejects_noncontiguous_sequence(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text(json.dumps(event(2,"session_created","2026-01-01T00:00:00+00:00")))
    with pytest.raises(ValueError, match="noncontiguous"):
        measure(p)
