"""Read-only measurements of genuine SWAAG JSONL session traces.

Usage: python scripts/live_trace_metrics.py /path/to/complete_history.jsonl [...]
The output intentionally omits prompts, tool arguments, file contents and paths.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path


def timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def measure(path: Path) -> dict:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError("empty session trace")
    session_ids = {row["session_id"] for row in rows}
    if len(session_ids) != 1:
        raise ValueError("mixed session identities")
    if any(row["sequence"] != index for index, row in enumerate(rows, start=1)):
        raise ValueError("noncontiguous event sequence")
    started = {}
    model_seconds = 0.0
    model_kinds = Counter()
    for row in rows:
        payload = row.get("payload", {})
        if row["type"] == "inference_request_started":
            started[payload["call_id"]] = timestamp(row["timestamp"])
        elif row["type"] == "inference_request_finished":
            call_id = payload["call_id"]
            if call_id not in started:
                raise ValueError("inference finish without start")
            model_seconds += (timestamp(row["timestamp"]) - started.pop(call_id)).total_seconds()
            model_kinds[payload["kind"]] += 1
    tool_names = [row["payload"]["tool_name"] for row in rows if row["type"] == "tool_result"]
    complete = any(row["type"] == "completion_evaluated" and row["payload"].get("complete") is True for row in rows)
    finished = any(row["type"] == "turn_finished" for row in rows)
    return {
        "session_id": rows[0]["session_id"],
        "events": len(rows),
        "wall_seconds": round((timestamp(rows[-1]["timestamp"]) - timestamp(rows[0]["timestamp"])).total_seconds(), 3),
        "completed_model_calls": sum(model_kinds.values()),
        "model_inference_wall_seconds_sum": round(model_seconds, 3),
        "unfinished_model_calls": len(started),
        "model_kinds": dict(sorted(model_kinds.items())),
        "tool_result_names": tool_names,
        "independent_completion_true": complete,
        "turn_finished": finished,
        "accepted": complete and finished and not started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps([measure(path) for path in args.traces], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
