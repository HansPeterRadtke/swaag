#!/usr/bin/env python3
"""Fail-closed, read-only verification of a real SWAAG CSV agent session.

This does not launch a model or fabricate an acceptance. Supply the guest's
existing input, output and complete_history.jsonl as explicit file paths.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path


def verify(input_csv: Path, output_csv: Path, history_jsonl: Path) -> dict:
    rows = list(csv.DictReader(io.StringIO(input_csv.read_text(encoding="utf-8"))))
    if not rows or "score" not in rows[0]:
        raise ValueError("input CSV requires score rows")
    values = [float(row["score"]) for row in rows]
    total = sum(values)
    average = total / len(values)
    expected = f"metric,value\nsum,{total:g}\naverage,{average}\n"
    actual = output_csv.read_text(encoding="utf-8")
    if actual != expected:
        raise ValueError("CSV artifact differs from independent calculation")
    events = [json.loads(line) for line in history_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not events or events[-1]["type"] != "turn_finished":
        raise ValueError("no completed autonomous turn")
    calls = [(x["sequence"], x["payload"]) for x in events if x["type"] == "tool_called"]
    results = {x["payload"].get("call_id"): (x["sequence"], x["payload"])
               for x in events if x["type"] == "tool_result"}
    expected_tools = ["load_tools", "list_files", "read_file", "calculator", "calculator", "write_file", "read_file"]
    if [p["tool_name"] for _, p in calls] != expected_tools:
        raise ValueError("unexpected model-selected tool sequence")
    selected = []
    for seq, payload in calls:
        result = results.get(payload.get("call_id"))
        if result is None or result[0] <= seq or result[1].get("tool_name") != payload["tool_name"]:
            raise ValueError("missing or mismatched tool receipt")
        selected.append((seq, payload, result[0], result[1]))
    if selected[2][1]["tool_input"].get("path") != "input.csv" or selected[2][3]["output"].get("text") != input_csv.read_text(encoding="utf-8"):
        raise ValueError("agent did not read the actual input CSV")
    calc_results = [item[3]["output"].get("result") for item in selected[3:5]]
    if calc_results != [int(total) if total.is_integer() else total, average]:
        raise ValueError("calculator receipts do not match input")
    write = selected[5]
    if (write[1]["tool_input"].get("path") != "summary.csv"
            or write[1]["tool_input"].get("content") != actual
            or write[3]["output"].get("written") is not True):
        raise ValueError("agent did not write exact output")
    reread = selected[6]
    if (reread[1]["tool_input"].get("path") != "summary.csv"
            or reread[3]["output"].get("text") != actual
            or reread[0] <= write[2]):
        raise ValueError("agent did not reread output after writing")
    if not any(x["type"] == "completion_evaluated" and x["payload"].get("complete") is True for x in events):
        raise ValueError("no successful completion evaluation")
    return {"accepted": True, "rows": len(rows), "sum": total, "average": average,
            "artifact_sha256": hashlib.sha256(actual.encode("utf-8")).hexdigest(),
            "events": len(events), "tools": expected_tools}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("output_csv", type=Path)
    parser.add_argument("history_jsonl", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.input_csv, args.output_csv, args.history_jsonl), indent=2))


if __name__ == "__main__":
    main()
