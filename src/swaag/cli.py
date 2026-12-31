from __future__ import annotations

import asyncio

import argparse
import json
import os
import sys
import subprocess

import requests
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

from swaag.config import AgentConfig, load_config
from swaag.history_quarantine import deletion_candidate_observed
from swaag.history import HistoryStore
from swaag.communication import CommunicationService, CommunicationStore
from swaag.mcp import McpAdapter
from swaag.operations_log import configure_operations_log
from swaag.runtime import AgentRuntime, BudgetExceededError
from swaag.model import ModelBackendSlotAdmissionError
from swaag.tools.registry import ToolRegistry
from swaag.utils import stable_json_dumps


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="swaag")
    parser.add_argument("--config", action="append", default=[], help="Path to a TOML config file. Can be passed multiple times.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ask_parser = subparsers.add_parser("ask", help="Run one foreground user turn through the persistent orchestrator.")
    ask_parser.add_argument("prompt", nargs="?", help="User prompt. If omitted, stdin is read.")
    ask_parser.add_argument("--root", type=Path, help="Explicit filesystem workspace root for this invocation.")
    ask_parser.add_argument("--session", help="Explicit lower-level agent session to resume instead of the user orchestrator.")

    chat_parser = subparsers.add_parser("chat", help="Interactive foreground chat with the persistent orchestrator.")
    chat_parser.add_argument("--root", type=Path, help="Explicit filesystem workspace root for this invocation.")
    chat_parser.add_argument("--session", help="Explicit lower-level agent session to resume instead of the user orchestrator.")

    doctor_parser = subparsers.add_parser("doctor", help="Check local llama.cpp connectivity and structured output paths.")
    doctor_parser.add_argument("--session", help="Optional session name or id.")
    doctor_parser.add_argument("--json", action="store_true", help="Print the result as JSON.")

    budget_parser = subparsers.add_parser("budget-demo", help="Show a budget report for a sample user input.")
    budget_parser.add_argument("prompt", nargs="?", help="User prompt. If omitted, stdin is read.")
    budget_parser.add_argument("--prompt-mode", choices=["standard", "lean"], default="standard")

    subparsers.add_parser("tools", help="List enabled tools.")

    sessions_parser = subparsers.add_parser("sessions", help="List stored sessions with names and metadata.")
    sessions_parser.add_argument("--json", action="store_true", help="Print as JSON.")

    rename_parser = subparsers.add_parser("rename", help="Rename a session.")
    rename_parser.add_argument("session", help="Session name, id, or 'latest'.")
    rename_parser.add_argument("new_name", help="New human-readable name.")

    control_parser = subparsers.add_parser("control", help="Send a control message to the active session.")
    control_parser.add_argument("message", help="Control message text.")
    control_parser.add_argument("--session", help="Session name or id. Defaults to latest active session.")
    control_parser.add_argument("--source", default="cli", help="Source tag for the message.")

    state_parser = subparsers.add_parser("state", help="Print reconstructed session state.")
    state_parser.add_argument("session", nargs="?", help="Session name or id. Defaults to latest.")

    history_parser = subparsers.add_parser("history", help="Inspect session history.")
    history_parser.add_argument("history_args", nargs="+",
        help="One of: <session>, show <session>, replay <session>, diff <session>, native-resume-status <session>, native-batch-resume-status <session>, detail <session> <query>.")
    history_parser.add_argument("--tail", type=int, default=0, help="Only print the last N events in show mode.")
    history_parser.add_argument("--event-type", action="append", default=[], help="Filter show output to these event types.")
    history_parser.add_argument("--topic", default="", help="Topic hint for detail mode.")
    history_parser.add_argument("--max-results", type=int, default=8, help="Max results in detail mode.")

    stream_parser = subparsers.add_parser(
        "history-stream", help="Verify or inspect an offline canonical deletion candidate without starting an agent.")
    stream_sub = stream_parser.add_subparsers(dest="stream_command", required=True)
    for action in ("verify", "window"):
        mode = stream_sub.add_parser(action)
        mode.add_argument("--candidate", required=True, type=Path,
                          help="Explicit closed, quarantined candidate directory.")
        mode.add_argument("--fence", required=True, type=Path,
                          help="Independently retained trusted fence file, outside the candidate.")
        if action == "window":
            mode.add_argument("--start-sequence", type=int, default=1)
            mode.add_argument("--limit", type=int, default=20)
            mode.add_argument("--max-bytes", type=int, default=8 * 1024 * 1024)

    notes_parser = subparsers.add_parser("notes", help="Print notes from reconstructed session state.")
    notes_parser.add_argument("session", nargs="?", help="Session name or id. Defaults to latest.")

    readers_parser = subparsers.add_parser("readers", help="Print reader states from reconstructed session state.")
    readers_parser.add_argument("session", nargs="?", help="Session name or id. Defaults to latest.")

    checkpoint_parser = subparsers.add_parser("checkpoint", help="Create or restore a code checkpoint.")
    checkpoint_sub = checkpoint_parser.add_subparsers(dest="checkpoint_command", required=True)
    ckpt_create = checkpoint_sub.add_parser("create", help="Create a checkpoint of the current workspace.")
    ckpt_create.add_argument("--session", help="Session name or id. Defaults to latest.")
    ckpt_create.add_argument("--label", default="", help="Human-readable label.")
    ckpt_create.add_argument("--workspace", default="", help="Workspace root directory. Defaults to cwd.")
    ckpt_restore = checkpoint_sub.add_parser("restore", help="Restore a code checkpoint.")
    ckpt_restore.add_argument("checkpoint_id", nargs="?", help="Checkpoint id to restore. Defaults to latest.")
    ckpt_restore.add_argument("--session", help="Session name or id. Defaults to latest.")
    ckpt_restore.add_argument("--workspace", default="", help="Workspace root to restore into. Defaults to checkpoint's original root.")
    checkpoint_sub.add_parser("list", help="List checkpoints for a session.").add_argument(
        "--session", help="Session name or id. Defaults to latest."
    )

    edit_parser = subparsers.add_parser("edit-dry-run", help="Preview a text edit without writing the file.")
    edit_parser.add_argument("--session", help="Session name or id.")
    edit_parser.add_argument("path")
    edit_parser.add_argument("operation", choices=["replace_exact", "replace_range", "insert_at", "delete_range", "replace_pattern_once", "replace_pattern_all"])
    edit_parser.add_argument("--old-text")
    edit_parser.add_argument("--new-text")
    edit_parser.add_argument("--start", type=int)
    edit_parser.add_argument("--end", type=int)
    edit_parser.add_argument("--position", type=int)
    edit_parser.add_argument("--replacement")
    edit_parser.add_argument("--insertion")
    edit_parser.add_argument("--pattern")

    subparsers.add_parser("mcp-stdio", help="Serve enabled SWAAG tools over MCP JSON-RPC on stdio.")
    mcp_http_parser = subparsers.add_parser(
        "mcp-http", help="Serve the dedicated loopback MCP-only Streamable HTTP endpoint."
    )
    mcp_http_parser.add_argument("--host", required=True, help="Explicit bind host.")
    mcp_http_parser.add_argument("--port", required=True, type=int, help="Explicit bind port.")

    communication_parser = subparsers.add_parser("communication", help="Use the durable communication/control service.")
    communication_sub = communication_parser.add_subparsers(dest="communication_command", required=True)
    communication_submit = communication_sub.add_parser("submit", help="Queue a correlated request for the main agent.")
    communication_submit.add_argument("message")
    communication_submit.add_argument("--session", help="Session name or id. Defaults to latest.")
    communication_submit.add_argument("--source", default="cli-communication")
    communication_status = communication_sub.add_parser("status", help="Read a correlated communication request status.")
    communication_status.add_argument("correlation_id")
    communication_process = communication_sub.add_parser("process", help="Process the next queued communication request.")
    communication_process.add_argument("--session", help="Optional exact target session id.")
    communication_serve = communication_sub.add_parser("serve", help="Serve the communication/control API over TCP until stopped.")
    communication_serve.add_argument("--host", help="Bind host; defaults to communication.host from config.")
    communication_serve.add_argument("--port", type=int, help="Bind port; defaults to communication.port from config.")
    communication_question = communication_sub.add_parser("ask-status", help="Answer a status/history question without mutating the target workspace.")
    communication_question.add_argument("question")
    communication_question.add_argument("--session", help="Session name or id. Defaults to latest.")
    return parser


def _read_prompt_value(value: str | None) -> str:
    if value is not None:
        return value
    data = sys.stdin.read()
    if not data.strip():
        raise SystemExit("No prompt provided")
    return data


def _read_optional_prompt_value(value: str | None) -> str:
    if value is not None:
        return value
    if sys.stdin.isatty():
        return ""
    return sys.stdin.read()


def _print_budget_table(report: dict) -> None:
    for name, payload in report.items():
        budget = payload["budget"]
        print(f"[{name}] prompt_mode={payload['prompt_mode']}")
        print(
            "  "
            f"input={budget['input_tokens']} reserved={budget['reserved_response_tokens']} "
            f"margin={budget['safety_margin_tokens']} required={budget['required_tokens']} "
            f"limit={budget['context_limit']} fits={budget['fits']} exact={budget['exact']}"
        )
        for item in budget["breakdown"]:
            print(
                "    "
                f"{item['name']}: tokens={item['tokens']} category={item['category']} "
                f"in_context={item['include_in_context']} exact={item['exact']}"
            )


def _print_tools(runtime: AgentRuntime) -> None:
    for tool in runtime.tools.enabled_tools(runtime.config):
        print(f"- {tool.name} [{tool.kind}]: {tool.description}")
        print(f"  schema={stable_json_dumps(tool.input_schema)}")


def _resolve_session_id(runtime: AgentRuntime, session_ref: str | None, *, latest_if_none: bool = True) -> str | None:
    """Resolve a session ref (name/id/None) to an id, optionally defaulting to latest."""
    return runtime.resolve_session_ref(session_ref, latest_if_none=latest_if_none)


def _run_ask(runtime: AgentRuntime, prompt: str, session_ref: str | None) -> int:
    effective_prompt = prompt
    if not effective_prompt.strip():
        state = runtime.create_or_load_user_session(session_ref)
        deferred = runtime.pop_next_deferred_task(state, reason="ask_without_prompt")
        if deferred is None:
            raise SystemExit("No prompt provided and no deferred task queued")
        effective_prompt = deferred.text
        result = runtime.run_turn_in_session(state, effective_prompt)
        print(result.assistant_text)
        print(f"\n[session={result.session_id} name={state.session_name}]", file=sys.stderr)
        return 3 if result.termination_reason is not None else 0
    if session_ref is not None:
        state = runtime.create_or_load_user_session(session_ref)
        result = runtime.run_turn_in_session(state, effective_prompt)
        print(result.assistant_text)
        print(f"\n[session={result.session_id} name={state.session_name}]", file=sys.stderr)
        return 3 if result.termination_reason is not None else 0
    service = CommunicationService.from_runtime(runtime)
    try:
        for event in service.iter_orchestrator_message(effective_prompt):
            if event["event"] == "assistant_progress":
                print(event["assistant_text"], flush=True)
            elif event["event"] == "completed":
                print(event["result"]["answer"], flush=True)
        state = service.orchestrator_runtime.create_or_load_user_session("SWAAG Orchestrator")
        print(f"\n[session={state.session_id} name={state.session_name}]", file=sys.stderr)
        return 0
    finally:
        service.close()


def _run_chat(runtime: AgentRuntime, session_ref: str | None) -> int:
    if session_ref is not None:
        state = runtime.create_or_load_user_session(session_ref)
        print(f"session={state.session_id} name={state.session_name}")
        print("Enter /exit or /quit to stop. /session shows current id. /deferred shows queued tasks.")
        while True:
            try:
                line = input("> ")
            except EOFError:
                print()
                break
            if not line.strip():
                continue
            if line.strip() in {"/exit", "/quit"}:
                break
            if line.strip() == "/session":
                print(f"{state.session_id} ({state.session_name})")
                continue
            if line.strip() == "/deferred":
                for task in state.deferred_tasks:
                    print(f"  [{task.task_id}] {task.text}")
                continue
            result = runtime.run_turn_in_session(state, line)
            print(result.assistant_text)
        return 0

    service = CommunicationService.from_runtime(runtime)
    try:
        state = service.orchestrator_runtime.create_or_load_user_session("SWAAG Orchestrator")
        print(f"session={state.session_id} name={state.session_name}")
        print("Enter /exit or /quit to stop. /session shows the persistent orchestrator session.")
        while True:
            try:
                line = input("> ")
            except EOFError:
                print()
                break
            if not line.strip():
                continue
            if line.strip() in {"/exit", "/quit"}:
                break
            if line.strip() == "/session":
                print(f"{state.session_id} ({state.session_name})")
                continue
            for event in service.iter_orchestrator_message(line):
                if event["event"] == "assistant_progress":
                    print(event["assistant_text"], flush=True)
                elif event["event"] == "completed":
                    print(event["result"]["answer"], flush=True)
        return 0
    finally:
        service.close()


def _run_doctor(runtime: AgentRuntime, emit_json: bool, session_ref: str | None) -> int:
    # Diagnostics must not append provider requests to the latest user session.
    # An interrupted doctor probe has an intentionally uncertain provider
    # effect; isolating the default probe prevents that diagnostic evidence
    # from making ordinary foreground work unrecoverable. An explicitly named
    # session remains an explicit request to diagnose that session.
    if session_ref is None:
        session_id = None
    else:
        session_id = _resolve_session_id(runtime, session_ref, latest_if_none=False)
        if session_id is None:
            raise FileNotFoundError(f"Session not found: {session_ref!r}")
    report = runtime.doctor(session_id=session_id)
    if emit_json:
        print(stable_json_dumps(report, indent=2))
    else:
        print(f"session_id={report['session_id']}")
        print(f"health={stable_json_dumps(report['health'])}")
        print(f"tokenize_probe_tokens={report['tokenize_probe_tokens']}")
        print(f"json_probe={report['json_probe']}")
        print(f"schema_probe={stable_json_dumps(report['schema_probe'])}")
    return 0


def _run_sessions(history: HistoryStore, emit_json: bool) -> int:
    entries = history.list_session_entries()
    if emit_json:
        print(stable_json_dumps(entries, indent=2))
        return 0
    if not entries:
        print("(no sessions)")
        return 0
    for entry in entries:
        session_id = entry.get("session_id", "")
        name = entry.get("session_name") or session_id
        updated = str(entry.get("updated_at", ""))[:16]
        turns = entry.get("turn_count", 0)
        active = " [active]" if entry.get("active") else ""
        checkpoints = entry.get("code_checkpoint_count", 0)
        ckpt_info = f" ckpts={checkpoints}" if checkpoints else ""
        print(f"{name:<30} {updated}  turns={turns}{ckpt_info}{active}  id={session_id}")
    return 0


def _run_rename(runtime: AgentRuntime, session_ref: str, new_name: str) -> int:
    state = runtime.history.rename_session(session_ref, new_name)
    print(f"Renamed to: {state.session_name}  (id={state.session_id})")
    return 0


def _run_control(runtime: AgentRuntime, message: str, session_ref: str | None, source: str) -> int:
    payload = runtime.queue_control_message(session_ref, message, source=source)
    active_info = f"active={payload['active']}"
    print(f"Queued control message {payload['control_id']} for session {payload['status']['session_name']} [{payload['status']['session_id']}] {active_info}")
    print(stable_json_dumps(payload["status"], indent=2))
    return 0


def _parse_history_args(values: list[str]) -> tuple[str, str, str]:
    """Return (mode, session_ref, extra) where extra is the detail query if mode=='detail'."""
    if not values:
        raise SystemExit("history requires a session id or subcommand")
    if values[0] in {"show", "replay", "diff", "native-resume-status", "native-batch-resume-status"}:
        if len(values) != 2:
            raise SystemExit(f"history {values[0]} requires exactly one session id")
        return values[0], values[1], ""
    if values[0] == "detail":
        if len(values) < 3:
            raise SystemExit("history detail requires: <session> <query>")
        return "detail", values[1], " ".join(values[2:])
    if len(values) != 1:
        raise SystemExit("history show mode takes exactly one session id or 'latest'")
    return "show", values[0], ""


def _print_history_events(history: HistoryStore, session_id: str, tail: int,
                          event_types: list[str]) -> int:
    events = history.read_history(session_id)
    if event_types:
        allowed = set(event_types)
        events = [event for event in events if event.event_type in allowed]
    if tail > 0:
        events = events[-tail:]
    for event in events:
        print(stable_json_dumps(asdict(event)))
    return 0


def _print_history_detail(result: dict, max_results: int) -> int:
    if max_results > 0:
        matches = result.get("matches", [])
        if len(matches) > max_results:
            result["result_limit_reached"] = True
        result["matches"] = matches[:max_results]
        result["match_count"] = len(result["matches"])
        result["result_limit"] = min(
            int(result.get("result_limit", max_results)),
            max_results,
        )
    print(stable_json_dumps(result, indent=2))
    return 0


def _run_staged_history_cli(config: AgentConfig, args) -> int:
    """No ordinary runtime, operation log, provider, or coordination stores."""
    if args.command not in {"sessions", "history"}:
        print("ERROR: Staged history deletion candidate is read-only.", file=sys.stderr)
        return 1
    history = HistoryStore(config.sessions.root, write_projections=False,
                           require_deletion_candidate=True)
    if args.command == "sessions":
        return _run_sessions(history, args.json)
    mode, session_ref, extra = _parse_history_args(args.history_args)
    if mode not in {"show", "detail"}:
        print("ERROR: Staged history deletion candidate is read-only.", file=sys.stderr)
        return 1
    session_id = history.resolve_session_ref(session_ref, latest_if_none=(session_ref in {"", "latest"}))
    if session_id is None:
        print(f"ERROR: Session not found: {session_ref!r}", file=sys.stderr)
        return 1
    if mode == "show":
        return _print_history_events(history, session_id, args.tail, args.event_type)
    policy = config.history_search
    result = history.query_history_details(
        session_id, extra, topic_hint=args.topic, max_results=policy.max_results,
        token_score=policy.token_score, exact_score=policy.exact_score,
        type_bonus=policy.type_bonus, preview_chars=policy.preview_chars)
    return _print_history_detail(result, args.max_results)


def _run_history(
    runtime: AgentRuntime,
    history_args: list[str],
    tail: int,
    event_types: list[str],
    topic: str,
    max_results: int,
) -> int:
    mode, session_ref, extra = _parse_history_args(history_args)
    session_id = _resolve_session_id(runtime, session_ref, latest_if_none=(session_ref in {"", "latest"}))
    if session_id is None:
        print(f"ERROR: Session not found: {session_ref!r}", file=sys.stderr)
        return 1

    if mode == "native-resume-status":
        from swaag.native_recovery_status import inspect_native_final_resume_source
        result=inspect_native_final_resume_source(runtime,session_id)
        print(stable_json_dumps(result,indent=2))
        return 0 if result['source_eligible'] else 3

    if mode == "native-batch-resume-status":
        from swaag.native_recovery_status import inspect_native_batch_final_resume_source
        result=inspect_native_batch_final_resume_source(runtime,session_id)
        print(stable_json_dumps(result,indent=2))
        return 0 if result['source_eligible'] else 3

    if mode == "show":
        return _print_history_events(runtime.history, session_id, tail, event_types)
    if mode == "replay":
        state = runtime.history.rebuild_from_history(session_id)
        print(stable_json_dumps(asdict(state), indent=2))
        return 0
    if mode == "diff":
        replayed = asdict(runtime.history.rebuild_from_history(session_id))
        projection_path = runtime.history.current_state_path(session_id)
        projection = None
        if projection_path.exists():
            projection = json.loads(projection_path.read_text(encoding="utf-8"))
        result = {
            "session_id": session_id,
            "projection_exists": projection is not None,
            "match": projection == replayed if projection is not None else False,
            "replayed_event_count": replayed.get("event_count"),
            "replayed_last_event_hash": replayed.get("last_event_hash"),
        }
        print(stable_json_dumps(result, indent=2))
        return 0
    if mode == "detail":
        result = runtime.query_history_details(
            session_ref=session_id,
            query_text=extra,
            topic_hint=topic,
        )
        return _print_history_detail(result, max_results)
    raise SystemExit(f"Unhandled history mode: {mode}")


def _run_state(runtime: AgentRuntime, session_ref: str | None) -> int:
    session_id = _resolve_session_id(runtime, session_ref, latest_if_none=True)
    if session_id is None:
        print("ERROR: No session found.", file=sys.stderr)
        return 1
    state = runtime.history.rebuild_from_history(session_id)
    print(stable_json_dumps(asdict(state), indent=2))
    return 0


def _run_notes(runtime: AgentRuntime, session_ref: str | None) -> int:
    session_id = _resolve_session_id(runtime, session_ref, latest_if_none=True)
    if session_id is None:
        print("ERROR: No session found.", file=sys.stderr)
        return 1
    state = runtime.history.rebuild_from_history(session_id)
    print(stable_json_dumps([asdict(note) for note in state.notes], indent=2))
    return 0


def _run_readers(runtime: AgentRuntime, session_ref: str | None) -> int:
    session_id = _resolve_session_id(runtime, session_ref, latest_if_none=True)
    if session_id is None:
        print("ERROR: No session found.", file=sys.stderr)
        return 1
    state = runtime.history.rebuild_from_history(session_id)
    print(stable_json_dumps({key: asdict(value) for key, value in state.reader_states.items()}, indent=2))
    return 0


def _run_checkpoint(runtime: AgentRuntime, args) -> int:
    cmd = args.checkpoint_command
    session_ref = getattr(args, "session", None)
    session_id = _resolve_session_id(runtime, session_ref, latest_if_none=True)
    if session_id is None:
        print("ERROR: No session found.", file=sys.stderr)
        return 1

    if cmd == "create":
        state = runtime.history.rebuild_from_history(session_id, write_projections=False)
        ckpt = runtime.create_code_checkpoint(state, label=args.label, workspace_root=args.workspace or None)
        print(f"Checkpoint created: {ckpt['checkpoint_id']}")
        print(f"  label={ckpt['label']}  files={ckpt['file_count']}  root={ckpt['workspace_root']}")
        print(f"  archive={ckpt['storage_path']}")
        return 0

    if cmd == "restore":
        state = runtime.history.rebuild_from_history(session_id, write_projections=False)
        checkpoint_id = getattr(args, "checkpoint_id", None) or "latest"
        result = runtime.restore_code_checkpoint(state, checkpoint_ref=checkpoint_id, workspace_root=args.workspace or None)
        print(f"Restored checkpoint {result['checkpoint_id']} ({result['label']})")
        print(f"  files={result['file_count']}  root={result['workspace_root']}")
        return 0

    if cmd == "list":
        state = runtime.history.rebuild_from_history(session_id)
        if not state.code_checkpoints:
            print("(no checkpoints)")
            return 0
        for ckpt in state.code_checkpoints:
            print(f"{ckpt.checkpoint_id}  {ckpt.label:<24}  files={ckpt.file_count}  {ckpt.created_at[:16]}")
        return 0

    raise SystemExit(f"Unhandled checkpoint command: {cmd}")


def _run_edit_dry_run(runtime: AgentRuntime, args) -> int:
    session_ref = getattr(args, "session", None)
    state = runtime.create_or_load_user_session(session_ref)
    raw_input = {
        "path": args.path,
        "operation": args.operation,
        "dry_run": True,
    }
    for key in ["start", "end", "position", "replacement", "insertion", "pattern", "old_text", "new_text"]:
        value = getattr(args, key)
        if value is not None:
            raw_input[key] = value
    result = runtime.execute_tool_once("edit_text", raw_input, session_id=state.session_id)
    if result.tool_result is None:
        print("ERROR: edit_text failed", file=sys.stderr)
        return 1
    print(stable_json_dumps(result.tool_result.output, indent=2))
    print(f"\n[session={result.session_id}]", file=sys.stderr)
    return 0


def _run_communication(runtime: AgentRuntime, args) -> int:
    service = CommunicationService.from_runtime(runtime)
    if args.communication_command == "submit":
        request = service.submit(args.session, args.message, source=args.source)
        print(stable_json_dumps(asdict(request), indent=2))
        return 0
    if args.communication_command == "status":
        print(stable_json_dumps(asdict(service.status(args.correlation_id)), indent=2))
        return 0
    if args.communication_command == "process":
        request = service.process_once(session_id=args.session)
        print(stable_json_dumps(asdict(request), indent=2) if request is not None else "null")
        return 0
    if args.communication_command == "serve":
        host = str(args.host or runtime.config.communication.host)
        port = int(args.port or runtime.config.communication.port)
        asyncio.run(service.serve_tcp(host, port))
        return 0
    if args.communication_command == "ask-status":
        print(service.answer_status_question(args.session, args.question))
        return 0
    raise ValueError(f"Unknown communication command: {args.communication_command}")


def _run_stream_history_cli(args) -> int:
    from swaag.history_deletion_streaming import (
        load_external_streaming_deletion_fence,
        read_streaming_canonical_deletion_window,
        require_streaming_canonical_deletion_candidate,
    )

    # No ordinary config, environment-selected sessions, logging, runtime,
    # telemetry, or model initialization belongs to this explicit offline path.
    if args.config:
        print("ERROR: history-stream does not use agent configuration", file=sys.stderr)
        return 1
    try:
        candidate = args.candidate.expanduser().absolute()
        fence = load_external_streaming_deletion_fence(
            args.fence, candidate_root=candidate)
        if args.stream_command == "verify":
            require_streaming_canonical_deletion_candidate(candidate, fence)
            result = {"verified": True, "scope": "canonical_offline_inspection_only",
                      "fence": fence.to_payload()}
        else:
            events = read_streaming_canonical_deletion_window(
                candidate, fence, start_sequence=args.start_sequence,
                limit=args.limit, max_bytes=args.max_bytes)
            result = {"verified": True, "scope": "canonical_offline_inspection_only",
                      "fence": fence.to_payload(), "events": [asdict(event) for event in events]}
        # Serialize only after entire admission succeeds. Never emit a valid
        # prefix from an unverified journal or a partially assembled window.
        print(stable_json_dumps(result))
        return 0
    except Exception:
        print("ERROR: offline streaming history inspection refused", file=sys.stderr)
        return 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "history-stream":
        return _run_stream_history_cli(args)
    config = load_config(args.config)
    if deletion_candidate_observed(config.sessions.root):
        try:
            return _run_staged_history_cli(config, args)
        except Exception as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

    otlp_export_runtime = None
    if (
        args.command == "communication"
        and args.communication_command == "serve"
    ):
        from swaag.telemetry_export import configure_otlp_export_from_environment

        otlp_export_runtime = configure_otlp_export_from_environment()

    if args.command in {"ask", "chat"}:
        if args.root is not None:
            # Only a direct CLI parameter changes explicit workspace authority.
            try:
                chosen_root = args.root.expanduser().resolve(strict=True)
            except (OSError, RuntimeError) as exc:
                parser.error(f"invalid --root: {exc}")
            if not chosen_root.is_dir():
                parser.error(f"--root is not a directory: {chosen_root}")
            config.tools.read_roots = [chosen_root]
        elif config.tools.read_roots == [Path(".")]:
            # The packaged default means the current *project*, not a leaf
            # executable directory such as /data/bin -> /data/infra/bin.
            # Explicitly configured roots and non-Git folders remain scoped.
            cwd = Path.cwd().resolve()
            project_root = cwd
            try:
                probe = subprocess.run(
                    ["git", "-C", str(cwd), "rev-parse", "--show-toplevel"],
                    capture_output=True, text=True, timeout=3, check=False,
                )
                if probe.returncode == 0 and probe.stdout.strip():
                    candidate = Path(probe.stdout.strip()).resolve(strict=True)
                    if candidate.is_dir() and cwd.is_relative_to(candidate):
                        project_root = candidate
            except (OSError, subprocess.SubprocessError, RuntimeError):
                pass
            config.tools.read_roots = [project_root]
        # Fingerprint the effective path authority, not only the unresolved
        # packaged '.' string. Persisted history can then detect scope changes.
        if isinstance(config.raw.get("tools"), dict):
            config.raw["tools"]["read_roots"] = [str(path) for path in config.tools.read_roots]
    # A blank foreground ask with no queued work is a local input case.  Do
    # not construct the model backend merely to tell the user there is nothing
    # to run; Core Q4 correctly requires broker admission during construction.
    # Existing deferred work is detected from durable history without consuming
    # it, then the ordinary runtime path below performs the actual resume.
    if args.command == "ask":
        prompt = _read_optional_prompt_value(args.prompt)
        if not prompt.strip():
            history = HistoryStore(config.sessions.root, write_projections=False)
            resolved = history.resolve_session_ref(args.session, latest_if_none=True)
            if resolved is None:
                print("No prompt provided and no deferred task queued", file=sys.stderr)
                return 2
            state = history.rebuild_from_history(resolved, write_projections=False)
            if not state.deferred_tasks:
                print("No prompt provided and no deferred task queued", file=sys.stderr)
                return 2
        args.prompt = prompt

    # Read-only session inspection is part of reconnect/restart usability and
    # must not depend on inference availability.
    if args.command in {"sessions", "state", "notes", "readers", "history"}:
        history = HistoryStore(config.sessions.root, write_projections=False)
        if args.command == "sessions":
            return _run_sessions(history, args.json)
        if args.command in {"state", "notes", "readers"}:
            session_ref = getattr(args, "session", None)
            session_id = history.resolve_session_ref(session_ref, latest_if_none=True)
            if session_id is None:
                print("ERROR: No session found.", file=sys.stderr)
                return 1
            state = history.rebuild_from_history(session_id, write_projections=False)
            if args.command == "state":
                print(stable_json_dumps(asdict(state), indent=2))
            elif args.command == "notes":
                print(stable_json_dumps([asdict(note) for note in state.notes], indent=2))
            else:
                print(stable_json_dumps({key: asdict(value) for key, value in state.reader_states.items()}, indent=2))
            return 0
        mode, session_ref, extra = _parse_history_args(args.history_args)
        session_id = history.resolve_session_ref(session_ref, latest_if_none=(session_ref in {"", "latest"}))
        if session_id is None:
            print(f"ERROR: Session not found: {session_ref!r}", file=sys.stderr)
            return 1
        if mode == "show":
            return _print_history_events(history, session_id, args.tail, args.event_type)
        if mode == "replay":
            state = history.rebuild_from_history(session_id, write_projections=False)
            print(stable_json_dumps(asdict(state), indent=2))
            return 0
        if mode == "diff":
            replayed = asdict(history.rebuild_from_history(session_id, write_projections=False))
            projection_path = history.current_state_path(session_id)
            projection = None
            if projection_path.exists():
                projection = json.loads(projection_path.read_text(encoding="utf-8"))
            print(stable_json_dumps({
                "session_id": session_id,
                "projection_exists": projection is not None,
                "match": projection == replayed if projection is not None else False,
                "replayed_event_count": replayed.get("event_count"),
                "replayed_last_event_hash": replayed.get("last_event_hash"),
            }, indent=2))
            return 0
        # Semantic detail/native recovery inspection retains its runtime path.

    # Submission only persists a correlated request.  Model inference belongs
    # to the later process step, so queueing must remain available offline.
    if args.command == "communication" and args.communication_command == "submit":
        history = HistoryStore(config.sessions.root, write_projections=False)
        session_id = history.resolve_session_ref(args.session, latest_if_none=True)
        if session_id is None:
            print("ERROR: No target session available", file=sys.stderr)
            return 1
        store = CommunicationStore(config.sessions.root, max_pending_requests=config.communication.max_pending_requests)
        try:
            request = store.create(session_id, args.message, source=args.source)
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        print(stable_json_dumps(asdict(request), indent=2))
        return 0

    # Polling an empty communication queue is a local read, not an inference
    # request.  Do not require a model booking when there is nothing to run.
    if args.command == "communication" and args.communication_command == "process":
        store = CommunicationStore(config.sessions.root, max_pending_requests=config.communication.max_pending_requests)
        if store.next_pending(args.session) is None:
            print("null")
            return 0

    # Correlated request status is durable local state and must remain
    # inspectable when inference is unavailable.
    if args.command == "communication" and args.communication_command == "status":
        store = CommunicationStore(config.sessions.root, max_pending_requests=config.communication.max_pending_requests)
        request = store.get(args.correlation_id)
        if request is None:
            print(f"ERROR: Unknown correlation id: {args.correlation_id}", file=sys.stderr)
            return 1
        print(stable_json_dumps(asdict(request), indent=2))
        return 0

    # Tool discovery is local configuration inspection, not a model call.
    if args.command == "tools":
        for tool in ToolRegistry().enabled_tools(config):
            print(f"- {tool.name} [{tool.kind}]: {tool.description}")
            print(f"  schema={stable_json_dumps(tool.input_schema)}")
        return 0

    # Renaming is durable session metadata and does not require inference.
    if args.command == "rename":
        history = HistoryStore(config.sessions.root)
        try:
            state = history.rename_session(args.session, args.new_name)
        except (ValueError, FileNotFoundError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        print(f"Renamed to: {state.session_name}  (id={state.session_id})")
        return 0

    # Control delivery is a durable local operation.  It must remain usable
    # while inference is unavailable, especially for cancellation/interruption.
    if args.command == "control":
        history = HistoryStore(config.sessions.root)
        session_id = history.resolve_session_ref(args.session, latest_if_none=False)
        if session_id is None and args.session is None:
            active = [entry for entry in history.list_session_entries() if entry.get("active")]
            if active:
                session_id = str(active[0]["session_id"])
        if session_id is None:
            session_id = history.resolve_session_ref(args.session, latest_if_none=True)
        if session_id is None:
            print("ERROR: No session available", file=sys.stderr)
            return 1
        try:
            payload = history.enqueue_control_message(session_id, args.message, source=args.source)
        except (ValueError, FileNotFoundError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        state = history.rebuild_from_history(session_id, write_projections=False)
        active = history.read_active_run(session_id) is not None
        print(f"Queued control message {payload['control_id']} for session {state.session_name} [{session_id}] active={active}")
        return 0

    # Status questions normally get a semantic answer from the model.  When the
    # enrolled model is unavailable, a truthful mechanical fallback is still
    # more useful than a backend-admission traceback.
    if args.command == "communication" and args.communication_command == "ask-status":
        history = HistoryStore(config.sessions.root, write_projections=False)
        session_id = history.resolve_session_ref(args.session, latest_if_none=True)
        if session_id is None:
            print("ERROR: No target session available", file=sys.stderr)
            return 1
        # An idle session has no live execution state for a semantic model to
        # interpret. Answer that common owner status check directly from the
        # durable store so an unavailable backend cannot add seconds of latency.
        active_run = history.read_active_run(session_id)
        # Status is read-only. Query the authoritative SQLite control state directly
        # instead of validating/indexing the complete append-only history first.
        pending = history._pending_control_snapshot(session_id)
        if active_run is not None:
            # Only ESRCH proves that the recorded process is gone. Missing
            # PID metadata, permission errors, and other OS failures cannot
            # establish a stale run and must not be reported as such.
            pid_confirmed_dead = False
            try:
                active_pid = int(active_run.get("pid", 0))
            except (TypeError, ValueError):
                active_pid = 0
            if active_pid > 0:
                try:
                    os.kill(active_pid, 0)
                except ProcessLookupError:
                    pid_confirmed_dead = True
                except OSError:
                    pass
            if pid_confirmed_dead:
                session_name = str(history._session_entry(session_id).get("session_name") or session_id)
                answer = f"{session_name} is not running; its last execution marker is stale."
                if pending:
                    answer += f" {len(pending)} control message{'s are' if len(pending) != 1 else ' is'} pending."
                print(answer)
                return 0
        if active_run is None:
            state = history.rebuild_from_history(session_id, write_projections=False)
            answer = f"{state.session_name or session_id} is idle."
            if pending:
                answer += f" {len(pending)} control message{'s are' if len(pending) != 1 else ' is'} pending."
            print(answer)
            return 0
        # Preserve the question-aware answer for active work whenever an admitted
        # runtime is available. Only a genuine admission/backend denial uses the
        # local snapshot.
        try:
            runtime = AgentRuntime(config)
        except ModelBackendSlotAdmissionError:
            pass
        else:
            try:
                return _run_communication(runtime, args)
            except (requests.RequestException, ModelBackendSlotAdmissionError) as exc:
                # A runtime can be constructible while its enrolled backend is
                # unavailable (for example an HTTP authorization denial). A
                # read-only status request must still degrade to the durable
                # local snapshot instead of exposing an implementation traceback.
                if runtime.history.has_unresolved_model_request(session_id):
                    raise
                print(
                    f"Status model unavailable ({type(exc).__name__}); using durable local status.",
                    file=sys.stderr,
                )
        state = history.rebuild_from_history(session_id, write_projections=False)
        active_run = history.read_active_run(session_id)
        pending = history.list_pending_control_messages(session_id)
        phase = "idle" if active_run is None else str(active_run.get("phase", "active"))
        detail = "" if active_run is None else str(active_run.get("detail", "")).strip()
        answer = f"{state.session_name or session_id} is {phase}."
        if detail:
            answer += f" {detail}"
        if pending:
            answer += f" {len(pending)} control message{'s are' if len(pending) != 1 else ' is'} pending."
        print(answer)
        return 0

    operations_log = configure_operations_log(
        config, component=f"cli:{args.command}"
    )
    try:
        runtime = AgentRuntime(config)
        if args.command == "edit-dry-run":
            return _run_edit_dry_run(runtime, args)
        if args.command == "ask":
            return _run_ask(runtime, _read_optional_prompt_value(args.prompt), args.session)
        if args.command == "chat":
            return _run_chat(runtime, args.session)
        if args.command == "doctor":
            return _run_doctor(runtime, args.json, args.session)
        if args.command == "budget-demo":
            report = runtime.budget_demo(_read_prompt_value(args.prompt), prompt_mode=args.prompt_mode)
            _print_budget_table(report)
            return 0
        if args.command == "tools":
            _print_tools(runtime)
            return 0
        if args.command == "sessions":
            return _run_sessions(runtime.history, args.json)
        if args.command == "rename":
            return _run_rename(runtime, args.session, args.new_name)
        if args.command == "control":
            return _run_control(runtime, args.message, args.session, args.source)
        if args.command == "history":
            return _run_history(runtime, args.history_args, args.tail, args.event_type, args.topic, args.max_results)
        if args.command == "state":
            return _run_state(runtime, getattr(args, "session", None))
        if args.command == "notes":
            return _run_notes(runtime, getattr(args, "session", None))
        if args.command == "readers":
            return _run_readers(runtime, getattr(args, "session", None))
        if args.command == "checkpoint":
            return _run_checkpoint(runtime, args)
        if args.command == "mcp-stdio":
            if not runtime.config.mcp.enabled:
                raise ValueError("MCP is disabled in configuration")
            if runtime.config.mcp.transport not in {"stdio", "both"}:
                raise ValueError("MCP stdio transport is disabled in configuration")
            McpAdapter(runtime).serve_stdio()
            return 0
        if args.command == "mcp-http":
            service = CommunicationService.from_runtime(runtime)
            asyncio.run(service.serve_mcp_http(args.host, args.port))
            return 0
        if args.command == "communication":
            try:
                return _run_communication(runtime, args)
            finally:
                if otlp_export_runtime is not None:
                    otlp_export_runtime.shutdown()
    except BudgetExceededError as exc:
        operations_log.event(
            "process_error",
            severity="ERROR",
            error_type=type(exc).__name__,
            error=str(exc),
        )
        print(str(exc), file=sys.stderr)
        if exc.report is not None:
            print(stable_json_dumps(asdict(exc.report), indent=2), file=sys.stderr)
        return 2
    except (FileNotFoundError, ValueError) as exc:
        operations_log.event(
            "process_error",
            severity="ERROR",
            error_type=type(exc).__name__,
            error=str(exc),
        )
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        operations_log.event(
            "process_error",
            severity="ERROR",
            error_type=type(exc).__name__,
            error=str(exc),
        )
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        operations_log.shutdown(reason="cli_exit")

    raise SystemExit(f"Unhandled command: {args.command}")
