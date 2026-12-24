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

from swaag.events import verify_event_integrity
from swaag.types import HistoryEvent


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
    previous_hash = None
    session_id = events[0]["session_id"]
    for index, row in enumerate(events, 1):
        if row.get("sequence") != index or row.get("session_id") != session_id:
            raise ValueError("noncontiguous or mixed-session history")
        try:
            verify_event_integrity(HistoryEvent(**row), previous_hash)
        except Exception as exc:
            raise ValueError("invalid source event hash or schema") from exc
        previous_hash = row["hash"]
    requests = [x for x in events if x["type"] == "model_request_sent"]
    responses = [x for x in events if x["type"] == "model_response_received"]
    request_ids = [x["payload"].get("call_id") for x in requests]
    response_ids = [x["payload"].get("call_id") for x in responses]
    if (not request_ids or any(not cid for cid in request_ids)
            or len(request_ids) != len(set(request_ids))
            or len(response_ids) != len(set(response_ids))
            or set(request_ids) != set(response_ids)):
        raise ValueError("unpaired or duplicate model request")
    request_positions = {x["payload"]["call_id"]: x["sequence"] for x in requests}
    if any(x["sequence"] <= request_positions[x["payload"]["call_id"]] for x in responses):
        raise ValueError("model response precedes its request")
    # A tool receipt alone does not establish that the model selected the tool.
    # Match each dispatched call, including exact arguments, to the preceding
    # model-selected action. Reject invented, omitted or reordered dispatches.
    selected_actions = [x for x in events if x["type"] == "agent_action_selected"]
    pending_actions = []
    last_response_sequence = 0
    last_selected_response_sequence = 0
    dispatched = []
    for event in events:
        kind = event["type"]
        if kind == "model_response_received":
            last_response_sequence = event["sequence"]
        elif kind == "agent_action_selected":
            if last_response_sequence <= last_selected_response_sequence:
                raise ValueError("action not preceded by a fresh model response")
            last_selected_response_sequence = last_response_sequence
            if pending_actions:
                raise ValueError("new action before previous tool dispatch completed")
            tool_calls = event["payload"].get("action", {}).get("tool_calls", [])
            if not isinstance(tool_calls, list):
                raise ValueError("invalid model-selected tool calls")
            pending_actions = [(x.get("tool_name"), x.get("arguments")) for x in tool_calls]
        elif kind == "tool_called":
            payload = event["payload"]
            if not pending_actions or (payload.get("tool_name"), payload.get("tool_input")) != pending_actions.pop(0):
                raise ValueError("tool dispatch not matched to model-selected action")
            dispatched.append(event["sequence"])
    if pending_actions:
        raise ValueError("model-selected tool calls were not dispatched")
    if not selected_actions or not dispatched:
        raise ValueError("missing model-selected tool actions")
    calls = [(x["sequence"], x["payload"]) for x in events if x["type"] == "tool_called"]
    receipts = [x for x in events if x["type"] == "tool_result"]
    result_ids = [x["payload"].get("call_id") for x in receipts]
    call_ids = [p.get("call_id") for _, p in calls]
    if (any(not cid for cid in call_ids)
            or len(set(call_ids)) != len(call_ids)
            or len(set(result_ids)) != len(result_ids)
            or set(call_ids) != set(result_ids)):
        raise ValueError("duplicate or unmatched tool receipts")
    results = {x["payload"].get("call_id"): (x["sequence"], x["payload"])
               for x in receipts}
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
    # The terminal completion decision must be the last one. An earlier true
    # verdict cannot authorize completion after a later false verdict.
    completion_events = [x for x in events if x["type"] == "completion_evaluated"]
    if (not completion_events
            or completion_events[-1]["payload"].get("complete") is not True
            or not reread[2] < completion_events[-1]["sequence"] < events[-1]["sequence"]):
        raise ValueError("no final successful completion evaluation after output reread")
    # A completion verdict cannot certify later unverified model work.
    # The terminal action/message may follow, but no new inference may start.
    final_verdict_sequence = completion_events[-1]["sequence"]
    if any(x["sequence"] > final_verdict_sequence
           for x in requests + responses):
        raise ValueError("model inference occurred after final completion verdict")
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
