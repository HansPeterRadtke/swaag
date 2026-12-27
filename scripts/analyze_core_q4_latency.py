#!/usr/bin/env python3
"""Summarize durable Q4 timings without printing prompts, credentials or responses.

Read-only: does not contact the broker or model. Only trusted local history
files should be supplied; malformed or partial events are skipped explicitly.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def summarize(path: Path) -> dict:
    rows = []
    malformed = 0
    for line in path.open(encoding="utf-8"):
        try:
            event = json.loads(line)
            if event.get("type") != "model_response_received":
                continue
            payload = event["payload"]
            c = payload["completion"]
            raw = c.get("raw_response") or {}
            native = raw.get("timings") or {}
            transport = raw.get("core_q4_transport_observation") or {}
            elapsed = float(c["elapsed_seconds"])
            first = float(c["first_token_seconds"])
            prompt = float(native.get("prompt_ms", 0)) / 1000
            generation = float(native.get("predicted_ms", 0)) / 1000
            headers = transport.get("headers_seconds")
            raw_request = c.get("raw_request") or {}
            booking = (raw_request.get("core_q4_booking")
                       or (raw.get("core_q4_booking") if isinstance(raw, dict) else None)
                       or {})
            admission = booking.get("admission_elapsed_seconds")
            rows.append({
                "sequence": event.get("sequence"),
                "kind": payload.get("kind", "unknown"),
                "elapsed_seconds": round(elapsed, 3),
                "first_token_seconds": round(first, 3),
                "headers_seconds": round(float(headers), 3) if headers is not None else None,
                "broker_admission_seconds": round(float(admission), 3) if admission is not None else None,
                "provider_prompt_seconds": round(prompt, 3) if "prompt_ms" in native else None,
                "provider_generation_seconds": round(generation, 3) if "predicted_ms" in native else None,
                "output_tokens": c.get("completion_tokens"),
                "prompt_tokens": c.get("prompt_tokens"),
            })
        except (ValueError, TypeError, KeyError, AttributeError, json.JSONDecodeError):
            malformed += 1
    return {"schema": "core_q4_latency_summary_v1", "model_calls": rows,
            "model_call_count": len(rows), "malformed_or_incomplete_events": malformed}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path, help="Path to local complete_history.jsonl")
    args = parser.parse_args()
    print(json.dumps(summarize(args.history), indent=2))


if __name__ == "__main__":
    main()
