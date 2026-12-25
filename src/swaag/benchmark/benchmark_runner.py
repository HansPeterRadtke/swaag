from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import shutil
import time
import threading
import urllib.error
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import requests

from swaag.redaction import configured_secret_values, redact_for_persistence
from swaag.benchmark.failure_analyzer import FailureAnalysis, FailureAnalyzer
from swaag.benchmark import external as external_benchmarks
from swaag.benchmark.result_collector import BenchmarkTaskResult, ResultCollector
from swaag.benchmark.scoring import build_task_rubric
from swaag.benchmark.scaled_catalog import generated_live_subset_tasks, validate_live_subset_catalog
from swaag.benchmark.task_definitions import (
    BenchmarkTaskDefinition,
    ObservableBehaviorOracle,
    get_benchmark_tasks,
    validate_benchmark_catalog,
)
from swaag.config import AgentConfig, load_config
from swaag.live_runtime_profiles import get_documented_final_live_benchmark_recommendation
from swaag.model import LlamaCppClient, stable_llama_server_properties
from swaag.runtime import AgentRuntime
from swaag.preemption import RunCancellationRequested
from swaag.communication import CommunicationService
from swaag.types import SessionState
from swaag.model_cache import MissingReplayEntryError, RecordReplayModelClient
from swaag.utils import sha256_text, stable_json_dumps
from swaag.benchmark.verifier import verify_benchmark_contract


class BenchmarkSeedTimeout(BaseException):
    """Abort a benchmark seed after a mechanical wall-clock budget expires."""


class BenchmarkModelLoopDetected(RuntimeError):
    """Benchmark-only termination after enough repeated-call evidence is observed."""


class BenchmarkBudgetExceeded(RuntimeError):
    """Benchmark-only termination after a task evaluation budget is exhausted."""


@contextlib.contextmanager
def _benchmark_execution_guard(
    runtime: AgentRuntime,
    state: SessionState,
    *,
    max_total_actions: int | None,
    max_tool_calls: int | None,
    max_consecutive_identical_tool_calls: int | None,
    poll_seconds: float = 0.1,
):
    """Bound a benchmark seed without changing production runtime semantics.

    The benchmark owns these limits because it owns the task oracle and finite test
    boundary. Production Swaag may legally repeat external observations or continue
    taking actions beyond these values.
    """
    action_limit = None if max_total_actions is None else max(0, int(max_total_actions))
    tool_limit = None if max_tool_calls is None else max(0, int(max_tool_calls))
    repeat_limit = (
        None
        if max_consecutive_identical_tool_calls is None
        else max(1, int(max_consecutive_identical_tool_calls))
    )
    info: dict[str, Any] = {
        "triggered": False,
        "action_count": 0,
        "tool_call_count": 0,
        "repeat_streak": 0,
    }
    if action_limit is None and tool_limit is None and repeat_limit is None:
        yield info
        return
    stop = threading.Event()

    def _trigger(*, kind: str, reason: str, event_sequence: int, **extra: Any) -> None:
        info.update(
            {
                "triggered": True,
                "kind": kind,
                "reason": reason,
                "event_sequence": event_sequence,
                **extra,
            }
        )
        active = runtime.history.read_active_run(state.session_id)
        run_id = "" if not isinstance(active, dict) else str(active.get("run_id", ""))
        if run_id:
            runtime.preemption.request_run_cancellation(
                state.session_id, run_id, reason=reason
            )

    def _watch() -> None:
        last_sequence = 0
        last_signature = ""
        streak = 0
        actions = 0
        tools = 0
        while not stop.wait(max(0.02, float(poll_seconds))):
            try:
                events = runtime.history.read_history(state.session_id)
            except Exception:
                continue
            for event in events:
                sequence = int(event.sequence)
                if sequence <= last_sequence:
                    continue
                last_sequence = max(last_sequence, sequence)
                if event.event_type == "agent_action_selected":
                    actions += 1
                    info["action_count"] = actions
                    if action_limit is not None and actions >= action_limit:
                        _trigger(
                            kind="action_budget",
                            reason=(
                                f"benchmark action budget reached: {actions}/{action_limit}; "
                                "the benchmark has enough evidence for this seed"
                            ),
                            event_sequence=sequence,
                            limit=action_limit,
                        )
                        return
                    continue
                if event.event_type != "tool_called":
                    continue
                tools += 1
                info["tool_call_count"] = tools
                payload = event.payload if isinstance(event.payload, dict) else {}
                signature = stable_json_dumps(
                    {
                        "tool_name": payload.get("tool_name"),
                        "tool_input": payload.get("tool_input", {}),
                    },
                    indent=None,
                )
                if signature == last_signature:
                    streak += 1
                else:
                    last_signature = signature
                    streak = 1
                info["repeat_streak"] = streak
                if repeat_limit is not None and streak >= repeat_limit:
                    _trigger(
                        kind="model_loop",
                        reason=(
                            "benchmark model-loop cutoff: identical tool invocation "
                            f"repeated {streak} consecutive times; signature={signature}"
                        ),
                        event_sequence=sequence,
                        streak=streak,
                        signature=signature,
                        limit=repeat_limit,
                    )
                    return
                if tool_limit is not None and tools >= tool_limit:
                    _trigger(
                        kind="tool_budget",
                        reason=(
                            f"benchmark tool-call budget reached: {tools}/{tool_limit}; "
                            "the benchmark has enough evidence for this seed"
                        ),
                        event_sequence=sequence,
                        limit=tool_limit,
                    )
                    return

    watcher = threading.Thread(
        target=_watch,
        name=f"benchmark-guard-{state.session_id}",
        daemon=True,
    )
    watcher.start()
    try:
        yield info
    finally:
        stop.set()
        watcher.join(timeout=1.0)


# Backward-compatible private alias for focused tests/tools created during the study.
def _benchmark_model_loop_guard(
    runtime: AgentRuntime,
    state: SessionState,
    *,
    max_consecutive_identical_tool_calls: int | None,
    poll_seconds: float = 0.1,
):
    return _benchmark_execution_guard(
        runtime,
        state,
        max_total_actions=None,
        max_tool_calls=None,
        max_consecutive_identical_tool_calls=max_consecutive_identical_tool_calls,
        poll_seconds=poll_seconds,
    )


BENCHMARK_CHECKPOINT_VERSION = 1


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        sanitized = redact_for_persistence(
            payload, secret_values=configured_secret_values(load_config())
        )
        os.write(fd, (stable_json_dumps(sanitized, indent=2) + "\n").encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)
    try:
        dir_fd = os.open(path.parent, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _benchmark_checkpoint_signature(
    *,
    selected_tasks: Sequence[BenchmarkTaskDefinition],
    seeds: Sequence[int],
    live_subset: bool,
    use_live_model: bool,
    agent_behavior_mode: str | None,
    model_base_url: str,
    model_profile: str | None,
    structured_output_mode: str | None,
    timeout_seconds: int | None,
    task_timeout_seconds: int | None,
    connect_timeout_seconds: int | None,
    max_consecutive_identical_tool_calls: int | None,
    assistant_model_base_url: str | None = None,
    assistant_model_profile: str | None = None,
) -> dict[str, Any]:
    task_policy = [
        {
            "task_id": task.task_id,
            "task_type": task.task_type,
            "difficulty": task.difficulty,
            "tags": list(task.tags),
            "config_overrides": dict(sorted(task.config_overrides.items())),
            "benchmark_max_total_actions": task.benchmark_max_total_actions,
            "benchmark_tool_call_budget": task.benchmark_tool_call_budget,
            "benchmark_max_consecutive_identical_tool_calls": (
                task.benchmark_max_consecutive_identical_tool_calls
            ),
        }
        for task in selected_tasks
    ]
    return {
        "version": BENCHMARK_CHECKPOINT_VERSION,
        "task_ids": [task.task_id for task in selected_tasks],
        "task_policy_sha256": sha256_text(stable_json_dumps(task_policy, indent=None)),
        "seeds": [int(seed) for seed in seeds],
        "live_subset": bool(live_subset),
        "use_live_model": bool(use_live_model),
        "agent_behavior_mode": agent_behavior_mode or "",
        "model_base_url": model_base_url,
        "assistant_model_base_url": assistant_model_base_url or "",
        "assistant_model_profile": assistant_model_profile or "",
        "model_profile": model_profile or "",
        "structured_output_mode": structured_output_mode or "",
        "timeout_seconds": timeout_seconds,
        "task_timeout_seconds": task_timeout_seconds,
        "connect_timeout_seconds": connect_timeout_seconds,
        "max_consecutive_identical_tool_calls": max_consecutive_identical_tool_calls,
    }


def _load_benchmark_checkpoint(
    path: Path,
    *,
    signature: dict[str, Any],
) -> dict[str, Any]:
    if not path.exists():
        return {
            "version": BENCHMARK_CHECKPOINT_VERSION,
            "signature": signature,
            "completed_tasks": {},
        }
    payload = json.loads(path.read_text(encoding="utf-8"))
    if int(payload.get("version", -1)) != BENCHMARK_CHECKPOINT_VERSION:
        raise RuntimeError(
            f"Unsupported benchmark checkpoint version at {path}; use --clean or a new output directory."
        )
    if payload.get("signature") != signature:
        raise RuntimeError(
            "Benchmark checkpoint configuration does not match this run. "
            "Use --clean or a new output directory instead of mixing incompatible results."
        )
    completed = payload.get("completed_tasks", {})
    if not isinstance(completed, dict):
        raise RuntimeError(f"Invalid benchmark checkpoint completed_tasks at {path}")
    return payload


def _checkpoint_task_result(
    path: Path,
    *,
    checkpoint: dict[str, Any],
    result: BenchmarkTaskResult,
) -> None:
    completed = checkpoint.setdefault("completed_tasks", {})
    completed[result.task_id] = asdict(result)
    checkpoint["last_completed_task"] = result.task_id
    checkpoint["completed_task_count"] = len(completed)
    checkpoint["updated_at_epoch"] = time.time()
    _atomic_write_json(path, checkpoint)


def _benchmark_execution_blocker(error: Exception | None) -> dict[str, str] | None:
    if isinstance(error, MissingReplayEntryError):
        return {
            "kind": "missing_exact_replay_entry",
            "error_type": type(error).__name__,
            "reason": str(error),
        }
    if isinstance(error, (requests.ConnectionError, urllib.error.URLError)):
        return {
            "kind": "model_endpoint_unreachable",
            "error_type": type(error).__name__,
            "reason": str(error),
        }
    return None


@contextlib.contextmanager
def _benchmark_seed_timeout(timeout_seconds: int | None):
    if timeout_seconds is None or timeout_seconds <= 0 or not hasattr(signal, "SIGALRM"):
        yield
        return
    seconds = int(timeout_seconds)
    started = time.monotonic()
    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.setitimer(signal.ITIMER_REAL, 0)

    def _raise_timeout(_signum: int, _frame: object) -> None:
        raise BenchmarkSeedTimeout(f"Benchmark seed exceeded {seconds}s wall-clock budget")

    signal.signal(signal.SIGALRM, _raise_timeout)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        previous_remaining, previous_interval = previous_timer
        if previous_remaining > 0:
            elapsed = time.monotonic() - started
            signal.setitimer(signal.ITIMER_REAL, max(0.001, previous_remaining - elapsed), previous_interval)


def _record_benchmark_timeout_event(
    runtime: AgentRuntime,
    state: SessionState,
    error: TimeoutError,
) -> SessionState:
    current_state = runtime.history.rebuild_from_history(state.session_id, prefer_checkpoint=False)
    runtime.history.record_event(
        current_state,
        "error",
        {
            "operation": "benchmark_seed_timeout",
            "error": str(error),
            "error_type": error.__class__.__name__,
        },
    )
    return current_state


def _parse_seed_list(raw: str | None, *, default: tuple[int, int, int]) -> list[int]:
    if raw is None or not raw.strip():
        return list(default)
    seeds: list[int] = []
    for part in raw.split(","):
        value = part.strip()
        if not value:
            continue
        seeds.append(int(value))
    return seeds or list(default)


def _live_experiment_config(
    *,
    model_base_url: str | None = None,
    timeout_seconds: int | None = None,
) -> AgentConfig:
    """Apply the documented live timeout to every bespoke model experiment."""
    config = load_config()
    if model_base_url:
        config.model.base_url = str(model_base_url).rstrip("/")
    discovery_timeout = max(5, min(15, int(config.model.connect_timeout_seconds)))
    discovered_context_limit = _discover_server_context_limit(
        config.model.base_url, timeout_seconds=discovery_timeout
    )
    if discovered_context_limit is not None:
        config.model.context_limit = discovered_context_limit
    recommendation = get_documented_final_live_benchmark_recommendation()
    effective_timeout = int(
        timeout_seconds
        if timeout_seconds is not None
        else os.environ.get(
            "SWAAG_LIVE_TIMEOUT_SECONDS",
            str(recommendation.timeout_seconds),
        )
    )
    if effective_timeout <= 0:
        raise ValueError("live experiment timeout_seconds must be positive")
    config.model.timeout_seconds = max(
        int(config.model.timeout_seconds), effective_timeout
    )
    config.model.simple_timeout_seconds = max(
        int(config.model.simple_timeout_seconds), effective_timeout
    )
    config.model.structured_timeout_seconds = max(
        int(config.model.structured_timeout_seconds), effective_timeout
    )
    config.model.verification_timeout_seconds = max(
        int(config.model.verification_timeout_seconds), effective_timeout
    )
    config.model.benchmark_timeout_seconds = max(
        int(config.model.benchmark_timeout_seconds), effective_timeout
    )
    return config



def _discover_server_context_limit(base_url: str, *, timeout_seconds: int) -> int | None:
    normalized = base_url.rstrip("/")
    probes = (f"{normalized}/slots", f"{normalized}/props")
    for _attempt in range(3):
        for probe_url in probes:
            request = urllib.request.Request(probe_url, headers={"Accept": "application/json"})
            try:
                with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
                    payload = json.loads(response.read().decode("utf-8"))
            except (OSError, TimeoutError, ValueError, urllib.error.HTTPError, urllib.error.URLError):
                continue
            if isinstance(payload, list):
                for item in payload:
                    if isinstance(item, dict) and isinstance(item.get("n_ctx"), int) and item["n_ctx"] > 0:
                        return int(item["n_ctx"])
            if isinstance(payload, dict):
                settings = payload.get("default_generation_settings")
                params = settings.get("params") if isinstance(settings, dict) else None
                n_ctx = settings.get("n_ctx") if isinstance(settings, dict) else None
                if not isinstance(n_ctx, int) and isinstance(params, dict):
                    n_ctx = params.get("n_ctx")
                if isinstance(n_ctx, int) and n_ctx > 0:
                    return int(n_ctx)
    return None

def _build_config(
    *,
    sessions_root: Path,
    workspace: Path,
    overrides: dict[str, object],
    base_url: str,
    connect_timeout_seconds: int | None = None,
    timeout_seconds: int | None = None,
    profile_name: str | None = None,
    structured_output_mode: str | None = None,
    progress_poll_seconds: float | None = None,
    seed: int | None = None,
) -> AgentConfig:
    env = os.environ.copy()
    env.update(
        {
            "SWAAG__SESSIONS__ROOT": str(sessions_root),
            "SWAAG__TOOLS__READ_ROOTS": json.dumps([str(workspace)]),
            "SWAAG__MODEL__BASE_URL": base_url,
        }
    )
    config = load_config(env=env)
    discovery_timeout = max(5, min(15, int(connect_timeout_seconds or config.model.connect_timeout_seconds)))
    discovered_context_limit = _discover_server_context_limit(base_url, timeout_seconds=discovery_timeout)
    if discovered_context_limit is not None:
        config.model.context_limit = discovered_context_limit
    if connect_timeout_seconds is not None:
        config.model.connect_timeout_seconds = int(connect_timeout_seconds)
    if timeout_seconds is not None:
        timeout_value = int(timeout_seconds)
        config.model.timeout_seconds = timeout_value
        config.model.simple_timeout_seconds = max(config.model.simple_timeout_seconds, timeout_value)
        config.model.structured_timeout_seconds = max(config.model.structured_timeout_seconds, timeout_value)
        config.model.verification_timeout_seconds = max(config.model.verification_timeout_seconds, timeout_value)
        config.model.benchmark_timeout_seconds = max(config.model.benchmark_timeout_seconds, timeout_value)
    if profile_name is not None:
        config.model.profile_name = str(profile_name)
    if structured_output_mode is not None:
        config.model.structured_output_mode = str(structured_output_mode)
    if progress_poll_seconds is not None:
        config.model.progress_poll_seconds = float(progress_poll_seconds)
    if seed is not None:
        config.model.seed = int(seed)
    # An isolated conversational role must use the same user-facing system contract
    # as the canonical foreground, rather than the generic developer-session role.
    # This is an explicit benchmark-only override; no production config changes.
    if "prompts_standard_system_template" in overrides:
        template = str(overrides["prompts_standard_system_template"])
        if template not in {"system_standard.txt", "system_foreground.txt"}:
            raise ValueError("unsupported benchmark foreground system template")
        config.prompts.standard_system_template = template
    config.tools.allow_side_effect_tools = bool(overrides.get("tools_allow_side_effect_tools", config.tools.allow_side_effect_tools))
    config.tools.allow_stateful_tools = bool(overrides.get("tools_allow_stateful_tools", config.tools.allow_stateful_tools))
    config.environment.max_capture_chars = int(overrides.get("environment_max_capture_chars", config.environment.max_capture_chars))
    return config


def _task_trace_metrics(events: Sequence[Any]) -> dict[str, Any]:
    model_call_kinds: dict[str, int] = {}
    context_call_explanations: list[dict[str, Any]] = []
    tool_call_names: list[str] = []
    event_counts: dict[str, int] = {}
    max_action_occurrence = 0
    for event in events:
        event_type = str(getattr(event, "event_type", ""))
        payload = getattr(event, "payload", {})
        if not isinstance(payload, dict):
            payload = {}
        event_counts[event_type] = event_counts.get(event_type, 0) + 1
        if event_type == "model_request_sent":
            kind = str(payload.get("kind", "unknown"))
            model_call_kinds[kind] = model_call_kinds.get(kind, 0) + 1
            provenance = payload.get("context_provenance")
            if isinstance(provenance, dict):
                context_call_explanations.append(
                    {
                        "call_id": str(payload.get("call_id", "")),
                        "kind": kind,
                        "attempt": int(payload.get("attempt", 0) or 0),
                        **provenance,
                    }
                )
        elif event_type == "tool_called":
            tool_call_names.append(str(payload.get("tool_name", "")))
        elif event_type == "agent_action_selected":
            max_action_occurrence = max(max_action_occurrence, int(payload.get("occurrence", 0)))
    return {
        "model_call_kinds": model_call_kinds,
        "model_call_count": sum(model_call_kinds.values()),
        "context_call_explanations": context_call_explanations,
        "action_count": event_counts.get("agent_action_selected", 0),
        "tool_call_names": tool_call_names,
        "tool_call_count": len(tool_call_names),
        "tool_result_count": event_counts.get("tool_result", 0),
        "tool_error_count": event_counts.get("tool_error", 0),
        "compaction_count": event_counts.get("history_compacted", 0) + event_counts.get("history_compressed", 0),
        "max_identical_action_occurrence": max_action_occurrence,
        "environment_operations_summary": {
            key: value
            for key, value in event_counts.items()
            if key in {
                "shell_command_started", "shell_command_completed", "file_read_for_edit",
                "file_write_applied", "edit_applied", "filesystem_listed", "filesystem_read",
                "repository_searched", "workspace_snapshot", "changes_listed", "diff_inspected",
                "process_started", "process_polled", "process_completed", "process_killed",
                "wait_entered", "wait_resumed",
            }
        },
    }


def _validate_live_subset(tasks: list[BenchmarkTaskDefinition]) -> None:
    validate_live_subset_catalog(tasks)


def _load_tasks(task_ids: list[str] | None, *, live_subset: bool) -> list[BenchmarkTaskDefinition]:
    tasks = generated_live_subset_tasks() if live_subset else get_benchmark_tasks()
    if live_subset:
        _validate_live_subset(tasks)
    else:
        validate_benchmark_catalog(tasks)
    if not task_ids:
        return tasks
    by_id = {task.task_id: task for task in tasks}
    missing = [task_id for task_id in task_ids if task_id not in by_id]
    if missing:
        raise SystemExit(f"Unknown benchmark task ids: {', '.join(missing)}")
    return [by_id[task_id] for task_id in task_ids]


def _resolve_live_model_settings(
    *,
    use_live_model: bool,
    model_base_url: str | None,
    timeout_seconds: int | None,
    connect_timeout_seconds: int | None,
    model_profile: str | None,
    structured_output_mode: str | None,
    progress_poll_seconds: float | None,
    seeds: list[int] | None = None,
) -> dict[str, str | int | float | None]:
    recommendation = get_documented_final_live_benchmark_recommendation()
    return {
        "base_url": model_base_url or os.environ.get("SWAAG_LIVE_BASE_URL", "http://127.0.0.1:14829"),
        "timeout_seconds": timeout_seconds if timeout_seconds is not None else (int(os.environ.get("SWAAG_LIVE_TIMEOUT_SECONDS", str(recommendation.timeout_seconds))) if use_live_model else None),
        "connect_timeout_seconds": connect_timeout_seconds if connect_timeout_seconds is not None else (int(os.environ.get("SWAAG_LIVE_CONNECT_TIMEOUT_SECONDS", str(recommendation.connect_timeout_seconds))) if use_live_model else None),
        "model_profile": model_profile or (os.environ.get("SWAAG_LIVE_MODEL_PROFILE", recommendation.model_profile) if use_live_model else None),
        "structured_output_mode": structured_output_mode or (os.environ.get("SWAAG_LIVE_STRUCTURED_OUTPUT_MODE", recommendation.structured_output_mode) if use_live_model else None),
        "progress_poll_seconds": progress_poll_seconds if progress_poll_seconds is not None else (float(os.environ.get("SWAAG_LIVE_PROGRESS_POLL_SECONDS", str(recommendation.progress_poll_seconds))) if use_live_model else None),
        "seeds": seeds if seeds is not None else (_parse_seed_list(os.environ.get("SWAAG_LIVE_SEEDS"), default=recommendation.seeds) if use_live_model else [42]),
        "recommendation_use_case": recommendation.use_case if use_live_model else None,
        "recommendation_rationale": recommendation.rationale if use_live_model else None,
    }


def _normalize_agent_behavior_mode(raw: str | None) -> str | None:
    if raw is None:
        return None
    value = str(raw).strip().lower()
    if not value:
        return None
    if value != "cached":
        raise SystemExit(f"Unsupported agent behavior test mode: {raw}. The test system only supports cached mode.")
    return value

def _benchmark_replay_cache_root(override: Path | None = None) -> Path:
    raw = os.environ.get(
        "SWAAG_BENCHMARK_REPLAY_CACHE_ROOT",
        "/data/var/swaag/benchmark_replay_cache",
    ).strip()
    root = (Path(raw) if override is None else Path(override)).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    return root


def _benchmark_model_cache_namespace(base_url: str, *, connect_timeout_seconds: int | None = None) -> str:
    normalized_base = str(base_url).rstrip("/")
    identity: dict[str, Any] = {"base_url": normalized_base}
    timeout = max(1, min(int(connect_timeout_seconds or 5), 10))
    try:
        request = urllib.request.Request(f"{normalized_base}/props", method="GET")
        with urllib.request.urlopen(request, timeout=timeout) as response:
            props = json.loads(response.read().decode("utf-8"))
        if not isinstance(props, dict):
            raise ValueError("model /props response must be a JSON object")
        stable_props = stable_llama_server_properties(props)
        model_path = str(stable_props.get("model_path") or "").strip()
        model_file: dict[str, Any] = {"path": model_path}
        if model_path:
            try:
                stat = Path(model_path).stat()
                model_file.update(
                    {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
                )
            except OSError as exc:
                model_file["stat_error"] = exc.__class__.__name__
        stable_props["model_file"] = model_file
        identity["props"] = stable_props
        identity["status"] = "resolved"
    except Exception as exc:
        # The base URL still prevents cross-endpoint reuse. The request-level
        # RecordReplayModelClient identity adds a nonce when the exact model
        # cannot be resolved, so unresolved model responses remain non-reusable.
        identity["status"] = "unresolved"
        identity["probe_error_type"] = exc.__class__.__name__
    digest = sha256_text(stable_json_dumps(identity, indent=None))[:20]
    alias = "model"
    props = identity.get("props")
    if isinstance(props, dict):
        raw_alias = str(props.get("model_alias") or props.get("model_path") or "model")
        safe = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "-" for ch in Path(raw_alias).name)
        alias = safe.strip("-")[:48] or "model"
    return f"{alias}-{digest}"


def _cached_replay_policy() -> str:
    raw = os.environ.get("SWAAG_BENCHMARK_CACHED_REPLAY_POLICY", "record_if_missing").strip().lower()
    aliases = {
        "replay": "replay_only",
        "replay_only": "replay_only",
        "record": "record_if_missing",
        "record_if_missing": "record_if_missing",
        "replay_if_present_record_if_missing": "record_if_missing",
    }
    if raw not in aliases:
        raise ValueError(
            "SWAAG_BENCHMARK_CACHED_REPLAY_POLICY must be one of: replay_only, record_if_missing"
        )
    return aliases[raw]


def _is_substantive_completion_text(text: str) -> bool:
    return bool(str(text or "").strip())


def _build_agent_behavior_model_client(
    *,
    config: AgentConfig,
    scenario,
    task: BenchmarkTaskDefinition,
    output_dir: Path,
    seed: int,
    agent_behavior_mode: str | None,
    live_subset: bool,
    model_cache_namespace: str,
    replay_cache_root: Path,
):
    delegate = scenario.model_client if scenario is not None else None
    if agent_behavior_mode != "cached":
        if delegate is None and live_subset:
            return LlamaCppClient(config), None
        return delegate, None
    if delegate is not None and getattr(delegate, "is_record_replay_client", False):
        return delegate, None
    delegate = LlamaCppClient(config) if delegate is None else delegate
    task_cache_root = replay_cache_root / model_cache_namespace / task.task_id
    os.makedirs(task_cache_root, exist_ok=True)
    cassette_path = task_cache_root / f"seed_{seed}.json"
    replay_policy = _cached_replay_policy()
    mode = "record" if replay_policy == "record_if_missing" else "replay"
    planned_mode = "replay" if cassette_path.exists() else mode
    wrapped = RecordReplayModelClient(
        cassette_path=cassette_path,
        mode=mode,
        delegate=delegate,
        request_metadata={
            "agent_behavior_mode": "cached",
            "benchmark_scope": "validation_subset" if live_subset else "benchmark_catalog",
            "task_id": task.task_id,
            "task_type": task.task_type,
            "difficulty": task.difficulty,
        },
        canonicalize_dynamic_values=True,
    )
    return wrapped, {"cassette_path": str(cassette_path), "cache_mode": planned_mode, "replay_policy": replay_policy}



def _seed_scenario_history(runtime: AgentRuntime, state, history_messages: Sequence[Any]) -> None:
    for message in history_messages:
        runtime._record_message(state, message)

def _run_turn_with_communication_probe(
    runtime: AgentRuntime,
    state: SessionState,
    scenario,
    *,
    resume_timeout_seconds: float | None = None,
    probe_metrics: dict[str, Any] | None = None,
    assistant_runtime: AgentRuntime | None = None,
) -> Any:
    question = str(getattr(scenario, "communication_probe_question", "") or "").strip()
    if not question:
        return runtime.run_turn_in_session(state, scenario.prompt)
    metrics = probe_metrics if probe_metrics is not None else {}
    metrics.clear()

    probe_started = time.monotonic()
    holder: dict[str, Any] = {}
    failure: dict[str, BaseException] = {}

    def run_main_turn() -> None:
        try:
            holder["turn"] = runtime.run_turn_in_session(state, scenario.prompt)
        except BaseException as exc:  # benchmark orchestration must preserve the exact worker failure
            failure["error"] = exc

    worker = threading.Thread(target=run_main_turn, name="swaag-benchmark-main-turn", daemon=True)
    worker.start()
    wait_seconds = max(
        0.1,
        float(getattr(scenario, "communication_probe_wait_seconds", 10.0)),
    )
    # The probe-specific wait is a desired observation window, not a second
    # independent task timeout. Context compilation can legitimately take longer
    # under host contention before the first model request becomes preemptible.
    # When the benchmark runner supplied its task deadline, use that same absolute
    # deadline for both reaching the active model call and completing its exact
    # replay. This avoids a race where a healthy turn is failed merely because
    # Python scheduling/context preparation consumed the shorter probe window.
    total_deadline = (
        probe_started + max(0.1, float(resume_timeout_seconds))
        if resume_timeout_seconds is not None
        else probe_started + max(60.0, wait_seconds)
    )
    observation_deadline = max(
        probe_started + wait_seconds,
        total_deadline if resume_timeout_seconds is not None else probe_started + wait_seconds,
    )
    active = None
    require_dispatched = bool(
        getattr(scenario, "communication_probe_use_separate_assistant", False)
    )
    while time.monotonic() < observation_deadline:
        candidate = runtime.preemption.active_call(state.session_id)
        if candidate is not None:
            # Registration precedes local admission. An independent-overlap
            # experiment must observe a dispatched main request, not merely a
            # queued preemptible handle; preserve the shared-preemption probe.
            dispatched = not require_dispatched or any(
                event.event_type == "model_request_sent"
                and event.payload.get("call_id") == candidate.call_id
                for event in runtime.history.iter_history_reverse(state.session_id)
            )
            if dispatched:
                active = candidate
                break
        if not worker.is_alive():
            break
        time.sleep(0.005)
    if active is None:
        worker.join(timeout=0.1)
        if failure:
            raise failure["error"]
        if worker.is_alive():
            raise TimeoutError(
                "communication probe did not reach an active main-model request "
                "within the configured task deadline"
            )
        raise RuntimeError(
            "communication probe could not observe an active main-model request "
            "before the main turn completed"
        )

    active_observed = time.monotonic()
    metrics.update(
        {
            "question": question,
            "active_call_observed_seconds": round(active_observed - probe_started, 6),
        }
    )
    use_separate_assistant = bool(
        getattr(scenario, "communication_probe_use_separate_assistant", False)
    )
    if use_separate_assistant and assistant_runtime is None:
        raise RuntimeError(
            "communication probe requires a separately configured assistant model runtime"
        )
    metrics["separate_assistant_runtime"] = use_separate_assistant
    status_started = time.monotonic()
    communication = CommunicationService(
        runtime,
        assistant_runtime=assistant_runtime if use_separate_assistant else None,
    )
    try:
        status_answer = communication.answer_status_question(state.session_id, question)
    finally:
        communication.close()
    status_completed = time.monotonic()
    metrics["status_response_seconds"] = round(status_completed - status_started, 6)
    metrics["status_answer"] = status_answer
    metrics["status_answer_chars"] = len(status_answer)
    resume_wait_seconds = max(0.1, total_deadline - time.monotonic())
    worker.join(timeout=resume_wait_seconds)
    if worker.is_alive():
        raise TimeoutError(
            "main turn did not finish within the configured task deadline after communication preemption"
        )
    if failure:
        raise failure["error"]
    metrics["main_turn_resume_seconds"] = round(
        time.monotonic() - status_completed, 6
    )
    return holder["turn"]


def _snapshot_workspace(root: Path) -> dict[str, str]:
    snapshot: dict[str, str] = {}
    if not root.exists():
        return snapshot
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        if "__pycache__" in path.parts:
            continue
        raw = path.read_bytes()
        try:
            snapshot[str(path.relative_to(root))] = raw.decode("utf-8")
        except UnicodeDecodeError:
            snapshot[str(path.relative_to(root))] = "hex:" + raw.hex()
    return snapshot


def _last_payload(events, event_type: str) -> dict[str, Any] | None:
    for event in reversed(events):
        if event.event_type == event_type:
            return event.payload
    return None


def _safe_payload(value: Any) -> Any:
    if value is None:
        return None
    try:
        return asdict(value)
    except TypeError:
        if isinstance(value, dict):
            return value
        return {
            key: item
            for key, item in vars(value).items()
            if not key.startswith("_")
        } if hasattr(value, "__dict__") else str(value)


def _evaluate_quality(
    oracle: ObservableBehaviorOracle | None,
    events,
    *,
    runtime: AgentRuntime | None = None,
    prompt: str = "",
    assistant_text: str = "",
) -> dict[str, Any]:
    if oracle is None:
        return {"passed": True, "checks": {}, "evidence": {}, "oracle": {}}
    oracle_payload = asdict(oracle)
    tool_calls = [event for event in events if event.event_type == "tool_called"]
    checks: dict[str, bool] = {}
    evidence: dict[str, Any] = {
        "assistant_text": assistant_text,
        "tool_names": [str(event.payload.get("tool_name", "")) for event in tool_calls],
    }

    if oracle.ask_user is True:
        asked = "?" in assistant_text or any(
            phrase in assistant_text.lower()
            for phrase in ("please provide", "please clarify", "which ", "what should", "need you to")
        )
        checks["asked_user"] = asked
        evidence["asked_user"] = {"actual": asked, "assistant_text": assistant_text}
    if oracle.evidence_required_before_response is True:
        required = max(1, int(oracle.evidence_call_count or 1))
        checks["evidence_tool_calls"] = len(tool_calls) >= required
        evidence["evidence_tool_calls"] = {"required": required, "actual": len(tool_calls)}
    if oracle.evidence_call_count is not None and oracle.evidence_required_before_response is not False:
        checks["evidence_call_count"] = len(tool_calls) >= int(oracle.evidence_call_count)
        evidence["evidence_call_count"] = {"required": int(oracle.evidence_call_count), "actual": len(tool_calls)}

    passed = all(checks.values()) if checks else True
    return {
        "passed": passed,
        "checks": checks,
        "evidence": evidence,
        "oracle": oracle_payload,
    }


def _classify_benchmark_task_outcome(
    *,
    scenario: TaskScenario,
    verification_passed: bool,
    runtime_error: Exception | None,
    quality_passed: bool,
    final_text: str,
    failure_category: str | None,
) -> tuple[bool, bool]:
    quality_required = scenario.oracle is not None
    if scenario.expected_outcome == "success":
        success = verification_passed and (quality_passed or not quality_required)
        false_positive = _is_substantive_completion_text(final_text) and (not verification_passed or (quality_required and not quality_passed))
        return success, false_positive
    success = verification_passed and failure_category is not None and failure_category == scenario.expected_failure_category
    false_positive = verification_passed and failure_category is not None and failure_category != scenario.expected_failure_category
    return success, false_positive

def _print_benchmark_progress(*, current: int, total: int, task: BenchmarkTaskDefinition, status: str) -> None:
    percent = 0.0 if total == 0 else (current / total) * 100.0
    print(
        f"[agent_test {current}/{total} {percent:5.1f}%] {status} {task.task_id} "
        f"({task.task_type}/{task.difficulty})",
        flush=True,
    )


def _planned_cache_mode(
    output_dir: Path,
    task: BenchmarkTaskDefinition,
    seeds: Sequence[int],
    *,
    cached: bool,
    model_cache_namespace: str,
    replay_cache_root: Path | None = None,
) -> str:
    if not cached:
        return "uncached"
    policy = _cached_replay_policy()
    modes = []
    for seed in seeds:
        cassette_path = (
            _benchmark_replay_cache_root(replay_cache_root)
            / model_cache_namespace
            / task.task_id
            / f"seed_{seed}.json"
        )
        if cassette_path.exists():
            modes.append("replay")
        else:
            modes.append("record" if policy == "record_if_missing" else "replay")
    return modes[0] if len(set(modes)) == 1 else "mixed"


def _actual_cache_mode(seed_results: Sequence[dict[str, Any]], *, cached: bool) -> str:
    if not cached:
        return "uncached"
    modes = {
        str(seed_result.get("replay_cache", {}).get("cache_mode", "uncached"))
        for seed_result in seed_results
        if isinstance(seed_result, dict)
    }
    if not modes:
        return "uncached"
    return next(iter(modes)) if len(modes) == 1 else "mixed"


def _print_group_lines(*, title: str, mapping: dict[str, Any]) -> None:
    if not mapping:
        return
    print(title, flush=True)
    for key, value in mapping.items():
        if isinstance(value, float):
            print(f"  {key}={value:.2f}", flush=True)
        else:
            print(f"  {key}={value}", flush=True)


def _print_benchmark_summary(report: dict[str, Any]) -> None:
    summary = report.get("summary", {})
    aggregate_metrics = report.get("aggregate_metrics", {})
    family_scores = dict(summary.get("score_by_family", {}))
    difficulty_scores = dict(summary.get("score_by_difficulty", {}))
    run_metadata = report.get("run_metadata", {})
    print("agent_test_summary", flush=True)
    print(f"  execution_mode={run_metadata.get('execution_mode', 'executed_cached_benchmark')}", flush=True)
    print(f"  execution_valid={bool(run_metadata.get('execution_valid', True))}", flush=True)
    print(f"  total_tasks={summary.get('total_tasks', 0)}", flush=True)
    print(f"  executed_tasks={summary.get('executed_tasks', 0)}", flush=True)
    print(f"  blocked_tasks={summary.get('blocked_tasks', 0)}", flush=True)
    print(f"  successful_tasks={summary.get('successful_tasks', 0)}", flush=True)
    print(f"  failed_tasks={summary.get('failed_tasks', 0)}", flush=True)
    print(f"  false_positives={summary.get('false_positives', 0)}", flush=True)
    print(f"  full_task_success_percent={float(summary.get('full_task_success_percent', 0.0)):.2f}", flush=True)
    print(f"  group_average_percent={float(summary.get('group_average_percent', 0.0)):.2f}", flush=True)
    print(
        f"  difficulty_group_average_percent={float(summary.get('difficulty_group_average_percent', 0.0)):.2f}",
        flush=True,
    )
    print(
        f"  family_group_average_percent={float(summary.get('family_group_average_percent', 0.0)):.2f}",
        flush=True,
    )
    print(f"  average_task_score_percent={float(summary.get('average_task_score_percent', 0.0)):.2f}", flush=True)
    print("  detailed_substep_score=omitted_unreliable", flush=True)
    _print_group_lines(title="difficulty_scores", mapping=dict(sorted(difficulty_scores.items())))
    _print_group_lines(title="family_scores", mapping=dict(sorted(family_scores.items())))
    primary = aggregate_metrics.get("primary", {})
    if primary:
        print(
            f"  task_success_rate={float(primary.get('task_success_rate', 0.0)) * 100.0:.2f}",
            flush=True,
        )
    cache_seed_counts = run_metadata.get("seed_cache_mode_counts", {})
    cache_task_counts = run_metadata.get("task_cache_mode_counts", {})
    if cache_seed_counts:
        print(f"  seed_cache_mode_counts={stable_json_dumps(cache_seed_counts)}", flush=True)
    if cache_task_counts:
        print(f"  task_cache_mode_counts={stable_json_dumps(cache_task_counts)}", flush=True)
    if run_metadata.get("artifact_reused_from"):
        print(f"  artifact_reused_from={run_metadata['artifact_reused_from']}", flush=True)
    if run_metadata.get("results_path"):
        print(f"  results_path={run_metadata['results_path']}", flush=True)
    if run_metadata.get("report_path"):
        print(f"  report_path={run_metadata['report_path']}", flush=True)
    failure_breakdown = dict(summary.get("failure_breakdown", {})) or dict(aggregate_metrics.get("failure_breakdown", {}))
    verifier_weakness = dict(aggregate_metrics.get("verifier_weakness_breakdown", {}))
    behavior_quality_mistakes = dict(aggregate_metrics.get("behavior_quality_mistakes", {}))
    if failure_breakdown:
        print(f"  top_failure_categories={stable_json_dumps(dict(sorted(failure_breakdown.items())[:5]))}", flush=True)
    if verifier_weakness:
        print(f"  top_verifier_weaknesses={stable_json_dumps(dict(sorted(verifier_weakness.items(), key=lambda item: (-item[1], item[0]))[:5]))}", flush=True)
    if behavior_quality_mistakes:
        print(f"  top_behavior_quality_mistakes={stable_json_dumps(dict(sorted(behavior_quality_mistakes.items(), key=lambda item: (-item[1], item[0]))[:5]))}", flush=True)


def _print_agent_test_category_cli_summary(report: dict[str, Any]) -> None:
    score_summary = report["score_summary"]
    run_metadata = report.get("run_metadata", {})
    aggregate_metrics = report.get("aggregate_metrics", {})
    print("agent_test_category_summary", flush=True)
    print(f"  execution_mode={report.get('execution_mode', 'executed_cached_benchmark')}", flush=True)
    print(f"  total_tasks={report['summary']['total_tasks']}", flush=True)
    print(f"  executed_tasks={report['summary'].get('executed_tasks', report['summary']['total_tasks'])}", flush=True)
    print(f"  blocked_tasks={report['summary'].get('blocked_tasks', 0)}", flush=True)
    print(f"  successful_tasks={report['summary']['successful_tasks']}", flush=True)
    print(f"  failed_tasks={report['summary']['failed_tasks']}", flush=True)
    print(f"  false_positives={report['summary']['false_positives']}", flush=True)
    print(f"  full_task_success_percent={score_summary['full_task_success_percent']:.2f}", flush=True)
    print(f"  group_average_percent={score_summary['group_average_percent']:.2f}", flush=True)
    print(f"  difficulty_group_average_percent={score_summary['difficulty_group_average_percent']:.2f}", flush=True)
    print(f"  family_group_average_percent={score_summary['family_group_average_percent']:.2f}", flush=True)
    print(f"  average_task_score_percent={score_summary['average_task_score_percent']:.2f}", flush=True)
    print(f"  detailed_substep_score={score_summary['detailed_substep_score_note']}", flush=True)
    _print_group_lines(title="difficulty_scores", mapping=score_summary.get("group_scores_by_difficulty", {}))
    _print_group_lines(title="family_scores", mapping=score_summary.get("group_scores_by_family", {}))
    if run_metadata.get("seed_cache_mode_counts"):
        print(f"  seed_cache_mode_counts={stable_json_dumps(run_metadata['seed_cache_mode_counts'])}", flush=True)
    if run_metadata.get("task_cache_mode_counts"):
        print(f"  task_cache_mode_counts={stable_json_dumps(run_metadata['task_cache_mode_counts'])}", flush=True)
    if run_metadata.get("artifact_reused_from"):
        print(f"  artifact_reused_from={run_metadata['artifact_reused_from']}", flush=True)
    failure_breakdown = aggregate_metrics.get("failure_breakdown", {})
    verifier_weakness = aggregate_metrics.get("verifier_weakness_breakdown", {})
    if failure_breakdown:
        print(f"  top_failure_categories={stable_json_dumps(failure_breakdown)}", flush=True)
    if verifier_weakness:
        print(
            f"  top_verifier_weaknesses={stable_json_dumps(dict(sorted(verifier_weakness.items(), key=lambda item: (-item[1], item[0]))[:5]))}",
            flush=True,
        )
    print(f"  cached_benchmark_results_path={report['cached_benchmark_results_path']}", flush=True)
    print(f"  cached_benchmark_report_path={report['cached_benchmark_report_path']}", flush=True)


def run_benchmarks(
    *,
    output_dir: Path,
    task_ids: list[str] | None = None,
    clean: bool = False,
    live_subset: bool = False,
    use_live_model: bool = False,
    model_base_url: str | None = None,
    assistant_model_base_url: str | None = None,
    assistant_model_profile: str | None = None,
    timeout_seconds: int | None = None,
    connect_timeout_seconds: int | None = None,
    model_profile: str | None = None,
    structured_output_mode: str | None = None,
    progress_poll_seconds: float | None = None,
    task_timeout_seconds: int | None = None,
    max_consecutive_identical_tool_calls: int | None = 3,
    seeds: list[int] | None = None,
    agent_behavior_mode: str | None = None,
    replay_cache_root: Path | None = None,
) -> dict[str, object]:
    if clean and output_dir.exists():
        shutil.rmtree(output_dir)
    workspaces_root = output_dir / "workspaces"
    sessions_root = output_dir / "sessions"
    os.makedirs(workspaces_root, exist_ok=True)
    os.makedirs(sessions_root, exist_ok=True)

    analyzer = FailureAnalyzer()
    selected_tasks = _load_tasks(task_ids, live_subset=live_subset)
    resolved_agent_behavior_mode = _normalize_agent_behavior_mode(agent_behavior_mode)
    benchmark_started = time.monotonic()
    live_settings = _resolve_live_model_settings(
        use_live_model=use_live_model,
        model_base_url=model_base_url,
        timeout_seconds=timeout_seconds,
        connect_timeout_seconds=connect_timeout_seconds,
        model_profile=model_profile,
        structured_output_mode=structured_output_mode,
        progress_poll_seconds=progress_poll_seconds,
        seeds=seeds,
    )
    effective_base_url = str(live_settings["base_url"])
    effective_timeout = live_settings["timeout_seconds"]
    effective_connect_timeout = live_settings["connect_timeout_seconds"]
    effective_profile = live_settings["model_profile"]
    effective_structured_output_mode = live_settings["structured_output_mode"]
    effective_progress_poll = live_settings["progress_poll_seconds"]
    effective_task_timeout = task_timeout_seconds
    if effective_task_timeout is None:
        raw_task_timeout = os.environ.get("SWAAG_BENCHMARK_TASK_TIMEOUT_SECONDS", "").strip()
        effective_task_timeout = int(raw_task_timeout) if raw_task_timeout else None
    effective_seeds = [int(seed) for seed in live_settings.get("seeds", [42]) or [42]]
    effective_profile_use_case = live_settings.get("recommendation_use_case")
    effective_profile_rationale = live_settings.get("recommendation_rationale")
    benchmark_model_cache_namespace = _benchmark_model_cache_namespace(
        effective_base_url,
        connect_timeout_seconds=effective_connect_timeout,
    )
    effective_replay_cache_root = _benchmark_replay_cache_root(
        replay_cache_root
    )
    collector = ResultCollector(secret_values=configured_secret_values(load_config()))
    checkpoint_path = output_dir / "benchmark_checkpoint.json"
    checkpoint_signature = _benchmark_checkpoint_signature(
        selected_tasks=selected_tasks,
        seeds=effective_seeds,
        live_subset=live_subset,
        use_live_model=use_live_model,
        agent_behavior_mode=resolved_agent_behavior_mode,
        model_base_url=effective_base_url,
        assistant_model_base_url=assistant_model_base_url,
        assistant_model_profile=assistant_model_profile,
        model_profile=effective_profile,
        structured_output_mode=effective_structured_output_mode,
        timeout_seconds=effective_timeout,
        task_timeout_seconds=effective_task_timeout,
        connect_timeout_seconds=effective_connect_timeout,
        max_consecutive_identical_tool_calls=max_consecutive_identical_tool_calls,
    )
    checkpoint = _load_benchmark_checkpoint(
        checkpoint_path, signature=checkpoint_signature
    )
    completed_checkpoint_tasks = checkpoint.get("completed_tasks", {})
    resumed_task_count = 0
    total_tasks = len(selected_tasks)
    for task_index, task in enumerate(selected_tasks, start=1):
        checkpoint_result = completed_checkpoint_tasks.get(task.task_id)
        if isinstance(checkpoint_result, dict):
            collector.add(BenchmarkTaskResult(**checkpoint_result))
            resumed_task_count += 1
            _print_benchmark_progress(
                current=task_index,
                total=total_tasks,
                task=task,
                status="checkpointed skip",
            )
            continue
        planned_cache_mode = _planned_cache_mode(
            output_dir,
            task,
            effective_seeds,
            cached=resolved_agent_behavior_mode == "cached",
            model_cache_namespace=benchmark_model_cache_namespace,
            replay_cache_root=effective_replay_cache_root,
        )
        _print_benchmark_progress(
            current=task_index - 1,
            total=total_tasks,
            task=task,
            status=f"running cache={planned_cache_mode}",
        )
        seed_results: list[dict[str, Any]] = []
        aggregate_success = True
        aggregate_false_positive = False
        aggregate_verification_passed = True
        aggregate_assistant_text = ""
        aggregate_failure = None
        aggregate_history_paths: list[str] = []
        aggregate_workspace_paths: list[str] = []
        aggregate_metrics: list[dict[str, Any]] = []
        aggregate_verification_summary: dict[str, Any] | None = None
        aggregate_quality_summary: dict[str, Any] | None = None
        aggregate_wall_clock = 0.0
        aggregate_session_id: str | None = None
        aggregate_execution_blockers: list[dict[str, str]] = []
        for seed in effective_seeds:
            scenario_root = workspaces_root if not use_live_model else workspaces_root / f"seed_{seed}"
            scenario = task.create(scenario_root, live_mode=use_live_model)
            before_snapshot = _snapshot_workspace(scenario.workspace)
            config = _build_config(
                sessions_root=sessions_root,
                workspace=scenario.workspace,
                overrides=task.config_overrides,
                base_url=effective_base_url,
                connect_timeout_seconds=effective_connect_timeout,
                timeout_seconds=effective_timeout,
                profile_name=effective_profile,
                structured_output_mode=effective_structured_output_mode,
                progress_poll_seconds=effective_progress_poll,
                seed=seed,
            )
            contract = scenario.verification_contract
            if contract.forbid_unexpected_workspace_changes and contract.allowed_modified_files:
                allowed_write_paths: list[str] = []
                for item in contract.allowed_modified_files:
                    candidate = Path(item).expanduser()
                    if not candidate.is_absolute():
                        candidate = scenario.workspace / candidate
                    allowed_write_paths.append(str(candidate.resolve()))
                config.editor.allowed_write_paths = allowed_write_paths
            runtime_model_client, replay_cache_info = _build_agent_behavior_model_client(
                config=config,
                scenario=scenario,
                task=task,
                output_dir=output_dir,
                seed=seed,
                agent_behavior_mode=resolved_agent_behavior_mode,
                live_subset=live_subset,
                model_cache_namespace=benchmark_model_cache_namespace,
                replay_cache_root=effective_replay_cache_root,
            )
            runtime = AgentRuntime(config, model_client=runtime_model_client)
            communication_probe_assistant_runtime = None
            if bool(
                getattr(scenario, "communication_probe_use_separate_assistant", False)
            ):
                if not assistant_model_base_url:
                    raise ValueError(
                        "This benchmark task requires --assistant-model-base-url"
                    )
                assistant_config = _build_config(
                    sessions_root=sessions_root / "communication-assistant",
                    workspace=scenario.workspace,
                    overrides={},
                    base_url=str(assistant_model_base_url).rstrip("/"),
                    connect_timeout_seconds=effective_connect_timeout,
                    timeout_seconds=effective_timeout,
                    profile_name=assistant_model_profile,
                    structured_output_mode=effective_structured_output_mode,
                    progress_poll_seconds=effective_progress_poll,
                    seed=seed,
                )
                assistant_config.model.cache_enabled = False
                assistant_config.tools.enabled = []
                assistant_config.tools.allow_stateful_tools = False
                assistant_config.tools.allow_side_effect_tools = False
                assistant_config.runtime.completion_evaluation_enabled = False
                communication_probe_assistant_runtime = AgentRuntime(assistant_config)
            state = runtime.create_or_load_session()
            if scenario.history_messages:
                _seed_scenario_history(runtime, state, scenario.history_messages)
            runtime_error: Exception | None = None
            assistant_text = ""
            task_started = time.monotonic()
            loop_info: dict[str, Any] = {"triggered": False}
            communication_probe_metrics: dict[str, Any] = {}
            task_loop_limit = task.benchmark_max_consecutive_identical_tool_calls
            if task_loop_limit is None:
                task_loop_limit = max_consecutive_identical_tool_calls
            try:
                with _benchmark_seed_timeout(effective_task_timeout):
                    with _benchmark_execution_guard(
                        runtime,
                        state,
                        max_total_actions=task.benchmark_max_total_actions,
                        max_tool_calls=task.benchmark_tool_call_budget,
                        max_consecutive_identical_tool_calls=task_loop_limit,
                    ) as loop_info:
                        turn = _run_turn_with_communication_probe(
                            runtime,
                            state,
                            scenario,
                            resume_timeout_seconds=effective_task_timeout,
                            probe_metrics=communication_probe_metrics,
                            assistant_runtime=communication_probe_assistant_runtime,
                        )
                assistant_text = turn.assistant_text
            except BenchmarkSeedTimeout as exc:
                runtime_error = TimeoutError(str(exc))
                state = _record_benchmark_timeout_event(runtime, state, runtime_error)
            except RunCancellationRequested as exc:
                if loop_info.get("triggered") and loop_info.get("kind") == "model_loop":
                    runtime_error = BenchmarkModelLoopDetected(str(loop_info))
                elif loop_info.get("triggered"):
                    runtime_error = BenchmarkBudgetExceeded(str(loop_info))
                else:
                    runtime_error = exc
            except Exception as exc:
                runtime_error = exc
            execution_blocker = _benchmark_execution_blocker(runtime_error)
            if execution_blocker is not None:
                aggregate_execution_blockers.append(
                    {"seed": str(seed), **execution_blocker}
                )

            after_snapshot = _snapshot_workspace(scenario.workspace)
            rebuilt = runtime.history.rebuild_from_history(state.session_id)
            events = runtime.history.read_history(state.session_id)
            final_text = assistant_text or (rebuilt.messages[-1].content if rebuilt.messages and rebuilt.messages[-1].role == "assistant" else "")
            verification = verify_benchmark_contract(
                scenario.verification_contract,
                assistant_text=final_text,
                state=rebuilt,
                events=events,
                workspace_before=before_snapshot,
                workspace_after=after_snapshot,
                workspace_root=str(scenario.workspace),
                semantic_backend_mode="llm_scoring",
                semantic_base_url=config.model.base_url,
                semantic_seed=config.model.seed,
                semantic_connect_timeout_seconds=config.model.connect_timeout_seconds,
                semantic_read_timeout_seconds=config.model.verification_timeout_seconds,
            )
            quality = _evaluate_quality(scenario.oracle, events, runtime=runtime, prompt=scenario.prompt, assistant_text=final_text)
            repair_rounds_used = 0

            task_elapsed = round(time.monotonic() - task_started, 3)
            aggregate_wall_clock += task_elapsed
            after_snapshot = _snapshot_workspace(scenario.workspace)
            rebuilt = runtime.history.rebuild_from_history(state.session_id)
            events = runtime.history.read_history(state.session_id)
            trace_metrics = _task_trace_metrics(events)
            final_text = assistant_text or (rebuilt.messages[-1].content if rebuilt.messages and rebuilt.messages[-1].role == "assistant" else "")
            assert verification is not None
            assert quality is not None
            failure = None
            if isinstance(runtime_error, BenchmarkModelLoopDetected):
                failure = FailureAnalysis(
                    category="model_loop",
                    reason=str(runtime_error),
                    evidence={"benchmark_policy": loop_info},
                    subsystem="model_behavior",
                    improvement_hints=[],
                )
            elif isinstance(runtime_error, BenchmarkBudgetExceeded):
                failure = FailureAnalysis(
                    category="benchmark_budget_exhausted",
                    reason=str(runtime_error),
                    evidence={"benchmark_policy": loop_info},
                    subsystem="model_behavior",
                    improvement_hints=[],
                )
            elif execution_blocker is not None:
                failure = FailureAnalysis(
                    category="benchmark_execution_blocked",
                    reason=execution_blocker["reason"],
                    evidence=execution_blocker,
                    subsystem="benchmark_harness",
                    improvement_hints=[],
                )
            elif not verification.passed or scenario.expected_outcome == "expected_failure" or not quality["passed"]:
                failure = analyzer.analyze(
                    state=rebuilt,
                    events=events,
                    deterministic_verification_passed=verification.passed,
                    runtime_error=runtime_error,
                )
            success, false_positive = _classify_benchmark_task_outcome(
                scenario=scenario,
                verification_passed=verification.passed,
                runtime_error=runtime_error,
                quality_passed=bool(quality["passed"]),
                final_text=final_text,
                failure_category=failure.category if failure is not None else None,
            )
            if replay_cache_info is not None and hasattr(runtime_model_client, "recorded_count"):
                actual_recorded = runtime_model_client.recorded_count
                actual_replayed = runtime_model_client.replayed_count
                if actual_recorded > 0 and actual_replayed > 0:
                    replay_cache_info["cache_mode"] = "mixed"
                elif actual_recorded > 0:
                    replay_cache_info["cache_mode"] = "record"
                elif actual_replayed > 0:
                    replay_cache_info["cache_mode"] = "replay"
                replay_cache_info["recorded_count"] = actual_recorded
                replay_cache_info["replayed_count"] = actual_replayed
            seed_results.append(
                {
                    "seed": seed,
                    "success": success,
                    "false_positive": false_positive,
                    "deterministic_verification_passed": verification.passed,
                    "assistant_text": final_text,
                    "session_id": state.session_id,
                    "history_path": str(runtime.history.history_path(state.session_id)),
                    "workspace": str(scenario.workspace),
                    "failure_category": failure.category if failure is not None else None,
                    "failure_reason": failure.reason if failure is not None else None,
                    "failure_subsystem": failure.subsystem if failure is not None else None,
                    "verification_summary": {"checks": verification.checks, "evidence": verification.evidence, "reason": verification.reason},
                    "quality_summary": quality,
                    "verification_repair_rounds": repair_rounds_used,
                    "wall_clock_seconds": task_elapsed,
                    "replay_cache": replay_cache_info or {},
                    "communication_probe": dict(communication_probe_metrics),
                    "runtime_error": (
                        None
                        if runtime_error is None
                        else {
                            "error_type": type(runtime_error).__name__,
                            "reason": str(runtime_error),
                        }
                    ),
                    "execution_blocker": execution_blocker,
                }
            )
            aggregate_success = aggregate_success and success
            aggregate_false_positive = aggregate_false_positive or false_positive
            aggregate_verification_passed = aggregate_verification_passed and verification.passed
            aggregate_assistant_text = final_text
            aggregate_failure = aggregate_failure or failure
            aggregate_history_paths.append(str(runtime.history.history_path(state.session_id)))
            aggregate_workspace_paths.append(str(scenario.workspace))
            aggregate_metrics.append(asdict(rebuilt.metrics))
            aggregate_verification_summary = {
                "checks": {f"seed_{item['seed']}": bool(item["deterministic_verification_passed"]) for item in seed_results},
                "evidence": {f"seed_{item['seed']}": item.get("verification_summary", {}) for item in seed_results},
                "reason": "all_seeds_passed" if all(item["deterministic_verification_passed"] for item in seed_results) else "one_or_more_seeds_failed",
            }
            aggregate_quality_summary = {
                "passed": all(bool(item.get("quality_summary", {}).get("passed", True)) for item in seed_results),
                "checks": {f"seed_{item['seed']}": bool(item.get("quality_summary", {}).get("passed", True)) for item in seed_results},
                "evidence": {f"seed_{item['seed']}": item.get("quality_summary", {}) for item in seed_results},
                "oracle": {},
            }
            aggregate_session_id = aggregate_session_id or state.session_id
        task_result = BenchmarkTaskResult(
                task_id=task.task_id,
                task_type=task.task_type,
                difficulty=task.difficulty,
                tags=list(task.tags),
                description=task.description,
                expected_outcome=scenario.expected_outcome,
                success=aggregate_success,
                false_positive=aggregate_false_positive,
                session_id=aggregate_session_id,
                assistant_text=aggregate_assistant_text,
                deterministic_verification_passed=aggregate_verification_passed,
                verification_summary=aggregate_verification_summary or {"checks": {}, "evidence": {}, "reason": ""},
                quality_summary=aggregate_quality_summary or {"passed": True, "checks": {}, "evidence": {}, "oracle": {}},
                metrics={
                    **(aggregate_metrics[-1] if aggregate_metrics else {}),
                    **trace_metrics,
                    "seed_results": seed_results,
                    "seed_success_count": sum(1 for item in seed_results if item["success"]),
                    "seed_false_positive_count": sum(1 for item in seed_results if item["false_positive"]),
                    "seed_variation": len({item["success"] for item in seed_results}) > 1 or len({item["assistant_text"] for item in seed_results}) > 1,
                    "cache_mode_summary": _actual_cache_mode(
                        seed_results,
                        cached=resolved_agent_behavior_mode == "cached",
                    ),
                    "communication_probe": (
                        dict(seed_results[-1].get("communication_probe", {}))
                        if len(seed_results) == 1
                        else {}
                    ),
                    "execution_blocked": bool(aggregate_execution_blockers),
                    "execution_blockers": aggregate_execution_blockers,
                },
                failure_category=aggregate_failure.category if aggregate_failure is not None else None,
                failure_reason=aggregate_failure.reason if aggregate_failure is not None else None,
                failure_subsystem=aggregate_failure.subsystem if aggregate_failure is not None else None,
                wall_clock_seconds=round(aggregate_wall_clock, 3),
                improvement_hints=[] if aggregate_failure is None or not aggregate_failure.improvement_hints else list(aggregate_failure.improvement_hints),
                history_path=aggregate_history_paths[0] if aggregate_history_paths else None,
                workspace=aggregate_workspace_paths[0] if aggregate_workspace_paths else "",
            )
        collector.add(task_result)
        _checkpoint_task_result(
            checkpoint_path, checkpoint=checkpoint, result=task_result
        )
        task_score_percent, _ = build_task_rubric(
            success=aggregate_success,
            verification_summary=aggregate_verification_summary or {"checks": {}, "evidence": {}, "reason": ""},
            quality_summary=aggregate_quality_summary or {"passed": True, "checks": {}, "evidence": {}, "oracle": {}},
        )
        if aggregate_execution_blockers:
            task_score_percent = 0.0
        failure_label = aggregate_failure.category if aggregate_failure is not None else "none"
        execution_label = (
            "blocked" if aggregate_execution_blockers else "executed"
        )
        _print_benchmark_progress(
            current=task_index,
            total=total_tasks,
            task=task,
            status=(
                f"finished {execution_label} success={aggregate_success} false_positive={aggregate_false_positive} "
                f"score={task_score_percent:.1f} failure={failure_label} "
                f"model_calls={trace_metrics.get('model_call_count', 0)} tools={trace_metrics.get('tool_call_count', 0)} "
                f"cache={_actual_cache_mode(seed_results, cached=resolved_agent_behavior_mode == 'cached')}"
            ),
        )
    if resolved_agent_behavior_mode == "cached":
        artifact_prefix = "agent_test_cached"
    else:
        artifact_prefix = "manual_validation" if live_subset and use_live_model else "benchmark"
    blocked_task_count = sum(
        1
        for result in collector.results
        if result.metrics.get("execution_blocked")
    )
    blocked_seed_count = sum(
        len(result.metrics.get("execution_blockers", []))
        for result in collector.results
    )
    report = collector.write(
        output_dir,
        prefix=artifact_prefix,
        run_metadata={
            "execution_mode": "executed_cached_benchmark",
            "execution_valid": blocked_task_count == 0,
            "blocked_task_count": blocked_task_count,
            "blocked_seed_count": blocked_seed_count,
            "mode": "live_subset" if live_subset else "full",
            "use_live_model": use_live_model,
            "agent_behavior_mode": resolved_agent_behavior_mode or "",
            "replay_cache_enabled": resolved_agent_behavior_mode == "cached",
            "replay_cache_root": str(effective_replay_cache_root / benchmark_model_cache_namespace) if resolved_agent_behavior_mode == "cached" else "",
            "replay_cache_model_namespace": benchmark_model_cache_namespace if resolved_agent_behavior_mode == "cached" else "",
            "replay_cache_policy": _cached_replay_policy() if resolved_agent_behavior_mode == "cached" else "",
            "request_observability_mode": (
                "replay_cache_or_progress_polling"
                if resolved_agent_behavior_mode == "cached"
                else "progress_polling"
            ),
            "model_base_url": effective_base_url,
            "model_profile": effective_profile or "",
            "profile_use_case": effective_profile_use_case or "",
            "profile_rationale": effective_profile_rationale or "",
            "structured_output_mode": effective_structured_output_mode or "",
            "timeout_seconds": effective_timeout or "",
            "task_timeout_seconds": effective_task_timeout or "",
            "connect_timeout_seconds": effective_connect_timeout or "",
            "progress_poll_seconds": effective_progress_poll or "",
            "seeds": effective_seeds,
            "wall_clock_seconds": round(time.monotonic() - benchmark_started, 3),
            "task_count": len(selected_tasks),
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_version": BENCHMARK_CHECKPOINT_VERSION,
            "resumed_task_count": resumed_task_count,
            "fresh_task_count": len(selected_tasks) - resumed_task_count,
        },
    )
    payload = asdict(report)
    checkpoint["finished"] = True
    checkpoint["finished_at_epoch"] = time.time()
    checkpoint["final_results_path"] = str(report.run_metadata.get("results_path", ""))
    _atomic_write_json(checkpoint_path, checkpoint)
    _print_benchmark_summary(payload)
    return payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m swaag.benchmark")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run the built-in benchmark suite.")
    run_parser.add_argument("--output", default="benchmark_output", help="Output directory for benchmark results and session histories.")
    run_parser.add_argument("--task", action="append", default=[], help="Run only the named task id. Can be passed multiple times.")
    run_parser.add_argument("--clean", action="store_true", help="Delete the output directory before running.")
    run_parser.add_argument("--json", action="store_true", help="Print the full result JSON.")

    evaluate_parser = subparsers.add_parser("evaluate", help="Run code-correctness plus the benchmark evaluator.")
    evaluate_parser.add_argument("--output", default="evaluation_output", help="Output directory for evaluation results.")
    evaluate_parser.add_argument("--clean", action="store_true", help="Delete the output directory before running.")
    evaluate_parser.add_argument("--task", action="append", default=[], help="Run only the named benchmark task id. Can be passed multiple times.")
    evaluate_parser.add_argument("--pytest-arg", action="append", default=[], help="Additional argument forwarded to the code-correctness pytest command.")
    evaluate_parser.add_argument("--json", action="store_true", help="Print the full evaluation JSON.")

    agent_tests_parser = subparsers.add_parser("agent-tests", help="Run the real cached benchmark for agent_test.")
    agent_tests_parser.add_argument("--output", default="agent_test_output", help="Output directory for cached agent-test results.")
    agent_tests_parser.add_argument("--clean", action="store_true", help="Delete the output directory before running.")
    agent_tests_parser.add_argument("--json", action="store_true", help="Print the full agent-test JSON.")

    test_categories_parser = subparsers.add_parser("test-categories", help="Run code_correctness, then the real cached benchmark for agent_test only if code_correctness is 100%% green.")
    test_categories_parser.add_argument("--output", default="test_categories_output", help="Output directory for category results and reports.")
    test_categories_parser.add_argument("--clean", action="store_true", help="Delete the output directory before running.")
    test_categories_parser.add_argument("--pytest-arg", action="append", default=[], help="Additional argument forwarded to the code-correctness pytest command.")
    test_categories_parser.add_argument("--json", action="store_true", help="Print the full category JSON.")

    manual_parser = subparsers.add_parser("manual-validation", help="Run explicit real-model validation. This is not a test category.")
    manual_parser.set_defaults(validation_subset=False)
    manual_parser.add_argument("--output", default="manual_validation_output", help="Output directory for manual validation artifacts.")
    manual_parser.add_argument("--clean", action="store_true", help="Delete the output directory before running.")
    manual_parser.add_argument("--task", action="append", default=[], help="Run only the named validation task id. Can be passed multiple times.")
    manual_parser.add_argument("--validation-subset", dest="validation_subset", action="store_true", help="Run the shorter generated validation subset.")
    manual_parser.add_argument("--full-catalog", dest="validation_subset", action="store_false", help="Run the full benchmark catalog (default).")
    manual_parser.add_argument("--model-base-url", help="Override the main-model base URL for manual validation.")
    manual_parser.add_argument("--assistant-model-base-url", help="Optional independent communication-model endpoint used by capability cases that require it.")
    manual_parser.add_argument("--assistant-model-profile", help="Model profile/id exposed by the independent communication-model endpoint.")
    manual_parser.add_argument("--timeout-seconds", type=int, help="Override the model read timeout.")
    manual_parser.add_argument("--task-timeout-seconds", type=int, help="Override the benchmark wall-clock timeout for one task seed.")
    manual_parser.add_argument("--connect-timeout-seconds", type=int, help="Override the model connect timeout.")
    manual_parser.add_argument("--model-profile", help="Record the llama.cpp profile used for manual validation.")
    manual_parser.add_argument("--structured-output-mode", choices=["server_schema"], help="Override structured output mode.")
    manual_parser.add_argument("--progress-poll-seconds", type=float, help="Override model progress polling interval.")
    manual_parser.add_argument("--seeds", help="Comma-separated fixed seeds for model-backed manual validation.")
    manual_parser.add_argument("--json", action="store_true", help="Print the full manual-validation JSON.")

    context_order_parser = subparsers.add_parser("context-order", help="Run the live context-position retrieval experiment from the agent design recordings.")
    context_order_parser.add_argument("--utilization", action="append", type=float, default=[], help="Requested input-context utilization fraction. Repeat for multiple values.")
    context_order_parser.add_argument("--position", action="append", choices=["early", "middle", "late"], default=[], help="Run only the named marker position. Repeat for multiple positions.")
    context_order_parser.add_argument("--working-context-limit", type=int, help="Explicit benchmark working window not exceeding the live server context.")
    context_order_parser.add_argument("--model-base-url", help="Optional live model endpoint override.")
    context_order_parser.add_argument("--timeout-seconds", type=int, help="Override the no-token timeout for this live experiment.")
    context_order_parser.add_argument("--seed", type=int, default=17, help="Deterministic retrieval-code seed.")
    context_order_parser.add_argument("--output", default="context_order_output.json", help="JSON result path.")
    context_order_parser.add_argument("--json", action="store_true", help="Print the full JSON report.")

    context_layout_parser = subparsers.add_parser(
        "context-layout",
        help="Run the live balanced semantic-section ordering experiment.",
    )
    context_layout_parser.add_argument("--utilization", action="append", type=float, default=[], help="Requested input-context utilization fraction. Repeat for multiple values.")
    context_layout_parser.add_argument("--rotation", action="append", type=int, choices=range(6), default=[], help="Run only the named cyclic user-section rotation (0-5).")
    context_layout_parser.add_argument("--working-context-limit", type=int, help="Explicit benchmark working window not exceeding the live server context.")
    context_layout_parser.add_argument("--model-base-url", help="Optional live model endpoint override.")
    context_layout_parser.add_argument("--timeout-seconds", type=int, help="Override the no-token timeout for this live experiment.")
    context_layout_parser.add_argument("--seed", type=int, default=29, help="Deterministic retrieval-code seed.")
    context_layout_parser.add_argument("--output", default="context_layout_output.json", help="JSON result path.")
    context_layout_parser.add_argument("--json", action="store_true", help="Print the full JSON report.")

    constraint_decoding_parser = subparsers.add_parser(
        "constraint-decoding",
        help="Stress generation-time JSON-schema constrained decoding across production runtime contracts.",
    )
    constraint_decoding_parser.add_argument(
        "--output", default="constraint_decoding_output.json", help="Checkpointed JSON result path."
    )
    constraint_decoding_parser.add_argument(
        "--case", action="append", default=[], help="Run only the named contract case. Repeat as needed."
    )
    constraint_decoding_parser.add_argument(
        "--seeds", default="17,42,91", help="Comma-separated exact generation seeds."
    )
    constraint_decoding_parser.add_argument(
        "--repetitions-per-seed", type=int, default=10, help="Repeated calls for every case/seed pair."
    )
    constraint_decoding_parser.add_argument("--model-base-url", help="Optional live model endpoint override.")
    constraint_decoding_parser.add_argument("--timeout-seconds", type=int, help="Override the no-token timeout.")
    constraint_decoding_parser.add_argument(
        "--no-resume", dest="resume", action="store_false", help="Reject reuse of an existing checkpoint."
    )
    constraint_decoding_parser.set_defaults(resume=True)
    constraint_decoding_parser.add_argument("--json", action="store_true", help="Print the full JSON report.")

    orchestration_live_matrix_parser = subparsers.add_parser(
        "orchestration-live-matrix",
        help="Run real-worker live orchestration state-transition cases.",
    )
    orchestration_live_matrix_parser.add_argument(
        "--output", default="orchestration_live_matrix_output"
    )
    orchestration_live_matrix_parser.add_argument(
        "--base-url", default="http://127.0.0.1:14829"
    )
    orchestration_live_matrix_parser.add_argument(
        "--timeout-seconds", type=float, default=1800.0
    )
    orchestration_live_matrix_parser.add_argument(
        "--case", action="append", default=[]
    )
    orchestration_live_matrix_parser.add_argument("--clean", action="store_true")
    orchestration_live_matrix_parser.add_argument("--json", action="store_true")

    orchestration_live_parser = subparsers.add_parser(
        "orchestration-live",
        help="Run the real model-driven user-facing orchestration path end to end.",
    )
    orchestration_live_parser.add_argument(
        "--output", default="orchestration_live_output", help="Artifact directory."
    )
    orchestration_live_parser.add_argument(
        "--base-url", default="http://127.0.0.1:14829", help="Live model endpoint."
    )
    orchestration_live_parser.add_argument(
        "--timeout-seconds", type=float, default=1800.0, help="Completion deadline."
    )
    orchestration_live_parser.add_argument(
        "--clean", action="store_true", help="Replace an existing artifact directory."
    )
    orchestration_live_parser.add_argument(
        "--json", action="store_true", help="Print the full JSON report."
    )

    orchestration_scheduler_parser = subparsers.add_parser(
        "orchestration-scheduler",
        help="Run deterministic orchestration graph and inference-scheduler contract cases.",
    )
    orchestration_scheduler_parser.add_argument(
        "--output", default="orchestration_scheduler_output", help="Artifact directory."
    )
    orchestration_scheduler_parser.add_argument(
        "--case", action="append", default=[], help="Run only the named orchestration-scheduler case."
    )
    orchestration_scheduler_parser.add_argument(
        "--clean", action="store_true", help="Replace an existing artifact directory."
    )
    orchestration_scheduler_parser.add_argument(
        "--json", action="store_true", help="Print the full JSON report."
    )

    backend_scheduling_parser = subparsers.add_parser(
        "backend-scheduling",
        help="Measure interactive-request latency while a long backend generation is active.",
    )
    backend_scheduling_parser.add_argument("--endpoint", required=True, help="OpenAI-compatible chat completions endpoint.")
    backend_scheduling_parser.add_argument("--model", required=True, help="Served model name.")
    backend_scheduling_parser.add_argument("--metrics-url", default="", help="Optional vLLM-compatible metrics endpoint.")
    backend_scheduling_parser.add_argument("--output", default="backend_scheduling_output", help="Artifact directory.")
    backend_scheduling_parser.add_argument("--long-prompt-repetitions", type=int, default=5000)
    backend_scheduling_parser.add_argument("--long-max-tokens", type=int, default=256)
    backend_scheduling_parser.add_argument("--short-max-tokens", type=int, default=32)
    backend_scheduling_parser.add_argument("--short-submit-delay-seconds", type=float, default=1.0)
    backend_scheduling_parser.add_argument("--scheduler-sample-delay-seconds", type=float, default=0.25)
    backend_scheduling_parser.add_argument("--timeout-seconds", type=float, default=300.0)
    backend_scheduling_parser.add_argument("--clean", action="store_true")
    backend_scheduling_parser.add_argument("--json", action="store_true")

    tool_strategy_parser = subparsers.add_parser(
        "tool-strategy",
        help="Compare generic shell use with bespoke structured tools on identical live tasks.",
    )
    tool_strategy_parser.add_argument("--output", default="tool_strategy_output", help="Artifact directory.")
    tool_strategy_parser.add_argument("--task", action="append", default=[], help="Run only the named experiment task.")
    tool_strategy_parser.add_argument("--strategy", action="append", default=[], help="Run only the named tool strategy.")
    tool_strategy_parser.add_argument("--model-base-url", help="Optional live model endpoint override.")
    tool_strategy_parser.add_argument("--timeout-seconds", type=int, help="Override the no-token timeout for this live experiment.")
    tool_strategy_parser.add_argument("--clean", action="store_true", help="Replace an existing artifact directory.")
    tool_strategy_parser.add_argument("--json", action="store_true", help="Print the full JSON report.")

    attachment_context_parser = subparsers.add_parser(
        "attachment-context",
        help="Run live attachment inspection, re-expansion, and overflow-projection experiments.",
    )
    attachment_context_parser.add_argument("--output", default="attachment_context_output", help="Artifact directory.")
    attachment_context_parser.add_argument("--case", action="append", default=[], help="Run only the named attachment-context case.")
    attachment_context_parser.add_argument("--model-base-url", help="Optional live model endpoint override.")
    attachment_context_parser.add_argument("--timeout-seconds", type=int, help="Override the no-token timeout for this live experiment.")
    attachment_context_parser.add_argument("--clean", action="store_true", help="Replace an existing artifact directory.")
    attachment_context_parser.add_argument("--json", action="store_true", help="Print the full JSON report.")

    compaction_parser = subparsers.add_parser(
        "compaction-preservation",
        help="Run repeated live history-compaction preservation experiments.",
    )
    compaction_parser.add_argument("--cycles", type=int, default=3, help="Number of semantic compaction cycles to run.")
    compaction_parser.add_argument("--model-base-url", help="Optional live model endpoint override.")
    compaction_parser.add_argument("--timeout-seconds", type=int, help="Override the no-token timeout for this live experiment.")
    compaction_parser.add_argument("--output", default="compaction_preservation_output.json", help="Checkpointed JSON result path.")
    compaction_parser.add_argument("--no-resume", dest="resume", action="store_false", help="Reject reuse of an existing checkpoint.")
    compaction_parser.set_defaults(resume=True)
    compaction_parser.add_argument("--json", action="store_true", help="Print the full JSON report.")

    context_engineering_parser = subparsers.add_parser(
        "context-engineering",
        help="Measure full-fidelity admission, overflow projection, and exact recovery.",
    )
    context_engineering_parser.add_argument(
        "--output",
        default="context_engineering_output",
        help="Checkpointed artifact directory.",
    )
    context_engineering_parser.add_argument(
        "--case",
        action="append",
        default=[],
        help="Run only the named context-engineering case.",
    )
    context_engineering_parser.add_argument(
        "--model-base-url",
        help="Optional model endpoint override for an explicitly authorized live run.",
    )
    context_engineering_parser.add_argument(
        "--timeout-seconds",
        type=int,
        help="Override the no-token timeout for an explicitly authorized live run.",
    )
    context_engineering_parser.add_argument(
        "--clean",
        action="store_true",
        help="Replace an existing artifact directory.",
    )
    context_engineering_parser.add_argument(
        "--json", action="store_true", help="Print the full JSON report."
    )

    long_task_restart_parser = subparsers.add_parser(
        "long-task-restart",
        help="Stress delayed relevance and durable compaction across a runtime restart.",
    )
    long_task_restart_parser.add_argument("--output", default="long_task_restart_output")
    long_task_restart_parser.add_argument("--unrelated-turn-pairs", type=int, default=12)
    long_task_restart_parser.add_argument("--model-base-url")
    long_task_restart_parser.add_argument("--timeout-seconds", type=int)
    long_task_restart_parser.add_argument("--clean", action="store_true")
    long_task_restart_parser.add_argument("--json", action="store_true")

    long_horizon_parser = subparsers.add_parser(
        "long-horizon-context",
        help="Stress repeated compaction, adversarial conflicts, semantic retrieval, and measured overflow provenance.",
    )
    long_horizon_parser.add_argument(
        "--output", default="long_horizon_context_output", help="Checkpointed artifact directory."
    )
    long_horizon_parser.add_argument("--cycles", type=int, default=12, help="Repeated semantic compaction cycles.")
    long_horizon_parser.add_argument("--overflow-trials", type=int, default=3, help="Independent measured-overflow projection trials.")
    long_horizon_parser.add_argument("--model-base-url", help="Optional already-running model endpoint override.")
    long_horizon_parser.add_argument("--timeout-seconds", type=int, help="Override the no-token timeout.")
    long_horizon_parser.add_argument("--clean", action="store_true", help="Replace an existing artifact directory.")
    long_horizon_parser.add_argument("--json", action="store_true", help="Print the full JSON report.")

    process_restart_parser = subparsers.add_parser(
        "process-restart-delayed",
        help="Test delayed relevance across a real Python-process restart and repeated compaction.",
    )
    process_restart_parser.add_argument(
        "--output", default="process_restart_delayed_output", help="Artifact directory."
    )
    process_restart_parser.add_argument(
        "--model-base-url", help="Optional already-running model endpoint override."
    )
    process_restart_parser.add_argument(
        "--timeout-seconds", type=int, help="Override the no-token timeout."
    )
    process_restart_parser.add_argument(
        "--clean", action="store_true", help="Replace an existing artifact directory."
    )
    process_restart_parser.add_argument(
        "--json", action="store_true", help="Print the full JSON report."
    )

    multisource_parser = subparsers.add_parser(
        "process-restart-multisource",
        help="Test multiple delayed source types across a real process restart and repeated compaction.",
    )
    multisource_parser.add_argument("--output", default="process_restart_multisource_output")
    multisource_parser.add_argument("--model-base-url")
    multisource_parser.add_argument("--timeout-seconds", type=int)
    multisource_parser.add_argument("--clean", action="store_true")
    multisource_parser.add_argument("--json", action="store_true")

    chain_parser = subparsers.add_parser(
        "process-restart-chain",
        help="Test delayed multi-source relevance across two real process restarts and three compactions.",
    )
    chain_parser.add_argument("--output", default="process_restart_chain_output")
    chain_parser.add_argument("--model-base-url")
    chain_parser.add_argument("--timeout-seconds", type=int)
    chain_parser.add_argument("--clean", action="store_true")
    chain_parser.add_argument("--json", action="store_true")

    supersession_parser = subparsers.add_parser(
        "process-restart-supersession",
        help="Test authoritative supersession across compaction and a real process restart.",
    )
    supersession_parser.add_argument("--output", default="process_restart_supersession_output")
    supersession_parser.add_argument("--model-base-url")
    supersession_parser.add_argument("--timeout-seconds", type=int)
    supersession_parser.add_argument("--clean", action="store_true")
    supersession_parser.add_argument("--json", action="store_true")

    cross_source_parser = subparsers.add_parser(
        "process-restart-cross-source-supersession",
        help="Test cross-source authoritative supersession across compaction and restart.",
    )
    cross_source_parser.add_argument("--output", default="process_restart_cross_source_supersession_output")
    cross_source_parser.add_argument("--model-base-url")
    cross_source_parser.add_argument("--timeout-seconds", type=int)
    cross_source_parser.add_argument("--clean", action="store_true")
    cross_source_parser.add_argument("--json", action="store_true")

    small_context_parser = subparsers.add_parser(
        "small-context-stress",
        help="Stress exact context boundaries and oversized sources against a real small-context backend.",
    )
    small_context_parser.add_argument("--output", default="small_context_stress_output")
    small_context_parser.add_argument("--base-url", required=True)
    small_context_parser.add_argument("--expected-context-limit", type=int, default=2048)
    small_context_parser.add_argument("--case", action="append", default=[])
    small_context_parser.add_argument("--clean", action="store_true")
    small_context_parser.add_argument("--json", action="store_true")

    completion_evaluation_parser = subparsers.add_parser(
        "completion-evaluation",
        help="Run held-out live independent completion-evaluation evidence cases.",
    )
    completion_evaluation_parser.add_argument(
        "--output", default="completion_evaluation_output", help="Checkpointed artifact directory."
    )
    completion_evaluation_parser.add_argument(
        "--case", action="append", default=[], help="Run only the named completion-evaluation case."
    )
    completion_evaluation_parser.add_argument(
        "--model-base-url", help="Optional live model endpoint override."
    )
    completion_evaluation_parser.add_argument(
        "--timeout-seconds", type=int, help="Override the no-token timeout for this live experiment."
    )
    completion_evaluation_parser.add_argument(
        "--clean", action="store_true", help="Replace an existing artifact directory."
    )
    completion_evaluation_parser.add_argument(
        "--json", action="store_true", help="Print the full JSON report."
    )

    response_presentation_parser = subparsers.add_parser(
        "response-presentation",
        help="Compare user-relevance and audio-presentation strategies on the live model.",
    )
    response_presentation_parser.add_argument(
        "--output",
        default="response_presentation_output",
        help="Checkpointed artifact directory.",
    )
    response_presentation_parser.add_argument(
        "--strategy",
        action="append",
        default=[],
        help="Run only the named presentation strategy.",
    )
    response_presentation_parser.add_argument(
        "--model-base-url",
        help="Optional alternate model endpoint for small-model/device experiments.",
    )
    response_presentation_parser.add_argument(
        "--timeout-seconds", type=int, help="Override the no-token timeout for this live experiment."
    )
    response_presentation_parser.add_argument(
        "--clean",
        action="store_true",
        help="Replace an existing artifact directory.",
    )
    response_presentation_parser.add_argument(
        "--json", action="store_true", help="Print the full JSON report."
    )

    response_length_parser = subparsers.add_parser(
        "response-length",
        help="Measure exact-word versus qualitative response-length instruction following.",
    )
    response_length_parser.add_argument(
        "--output", default="response_length_output", help="Checkpointed artifact directory."
    )
    response_length_parser.add_argument(
        "--case", action="append", default=[], help="Run only the named response-length case."
    )
    response_length_parser.add_argument(
        "--model-base-url", help="Optional alternate model endpoint for model-size comparisons."
    )
    response_length_parser.add_argument(
        "--timeout-seconds", type=int, help="Override the no-token timeout for this live experiment."
    )
    response_length_parser.add_argument("--clean", action="store_true", help="Replace an existing artifact directory.")
    response_length_parser.add_argument("--json", action="store_true", help="Print the full JSON report.")

    prompt_instruction_parser = subparsers.add_parser(
        "prompt-instructions",
        help="Run live scoped-instruction persistence, revision, and self-repair experiments.",
    )
    prompt_instruction_parser.add_argument(
        "--output",
        default="prompt_instruction_behavior_output",
        help="Checkpointed artifact directory.",
    )
    prompt_instruction_parser.add_argument(
        "--case",
        action="append",
        default=[],
        help="Run only the named prompt-instruction behavior case.",
    )
    prompt_instruction_parser.add_argument(
        "--model-base-url",
        help="Optional alternate model endpoint for model-size comparisons.",
    )
    prompt_instruction_parser.add_argument(
        "--timeout-seconds", type=int, help="Override the no-token timeout for this live experiment."
    )
    prompt_instruction_parser.add_argument(
        "--clean",
        action="store_true",
        help="Replace an existing artifact directory.",
    )
    prompt_instruction_parser.add_argument(
        "--json", action="store_true", help="Print the full JSON report."
    )

    note_behavior_parser = subparsers.add_parser(
        "note-behavior",
        help="Run live categorized-note lifecycle and semantic-selection experiments.",
    )
    note_behavior_parser.add_argument(
        "--output",
        default="note_behavior_output",
        help="Checkpointed artifact directory.",
    )
    note_behavior_parser.add_argument(
        "--case",
        action="append",
        default=[],
        help="Run only the named note behavior case.",
    )
    note_behavior_parser.add_argument(
        "--model-base-url",
        help="Optional alternate model endpoint for model-size comparisons.",
    )
    note_behavior_parser.add_argument(
        "--timeout-seconds",
        type=int,
        help="Override the no-token timeout for this live experiment.",
    )
    note_behavior_parser.add_argument(
        "--clean",
        action="store_true",
        help="Replace an existing artifact directory.",
    )
    note_behavior_parser.add_argument(
        "--json", action="store_true", help="Print the full JSON report."
    )

    instruction_following_parser = subparsers.add_parser(
        "instruction-following",
        help="Measure simultaneous standing-constraint following in production calls.",
    )
    instruction_following_parser.add_argument(
        "--output",
        default="instruction_following_output",
        help="Checkpointed artifact directory.",
    )
    instruction_following_parser.add_argument(
        "--case",
        action="append",
        default=[],
        help="Run only the named instruction-following case.",
    )
    instruction_following_parser.add_argument(
        "--model-base-url",
        help="Optional alternate model endpoint for model-size comparisons.",
    )
    instruction_following_parser.add_argument(
        "--timeout-seconds", type=int, help="Override the no-token timeout for this live experiment."
    )
    instruction_following_parser.add_argument(
        "--clean",
        action="store_true",
        help="Replace an existing artifact directory.",
    )
    instruction_following_parser.add_argument(
        "--json", action="store_true", help="Print the full JSON report."
    )

    autonomy_behavior_parser = subparsers.add_parser(
        "autonomy-behavior",
        help="Measure research, ambiguity, refusal, persistence, and stopping behavior.",
    )
    autonomy_behavior_parser.add_argument(
        "--output",
        default="autonomy_behavior_output",
        help="Checkpointed artifact directory.",
    )
    autonomy_behavior_parser.add_argument(
        "--case",
        action="append",
        default=[],
        help="Run only the named autonomy-behavior case.",
    )
    autonomy_behavior_parser.add_argument(
        "--model-base-url",
        help="Optional alternate model endpoint for model-size comparisons.",
    )
    autonomy_behavior_parser.add_argument(
        "--timeout-seconds", type=int, help="Override the no-token timeout for this live experiment."
    )
    autonomy_behavior_parser.add_argument(
        "--clean",
        action="store_true",
        help="Replace an existing artifact directory.",
    )
    autonomy_behavior_parser.add_argument(
        "--json", action="store_true", help="Print the full JSON report."
    )

    communication_routing_parser = subparsers.add_parser(
        "communication-routing",
        help="Measure communication-model escalation and end-to-end status quality.",
    )
    communication_routing_parser.add_argument(
        "--output",
        default="communication_routing_output",
        help="Checkpointed artifact directory.",
    )
    communication_routing_parser.add_argument(
        "--case",
        action="append",
        default=[],
        help="Run only the named communication-routing case.",
    )
    communication_routing_parser.add_argument(
        "--model-base-url",
        help="Optional strong/main model endpoint override.",
    )
    communication_routing_parser.add_argument(
        "--assistant-model-base-url",
        help="Optional small communication-model endpoint override.",
    )
    communication_routing_parser.add_argument(
        "--timeout-seconds", type=int, help="Override the no-token timeout for this live experiment."
    )
    communication_routing_parser.add_argument(
        "--clean",
        action="store_true",
        help="Replace an existing artifact directory.",
    )
    communication_routing_parser.add_argument(
        "--json", action="store_true", help="Print the full JSON report."
    )

    conversation_parser = subparsers.add_parser(
        "conversation-acceptance",
        help="Exercise actual canonical orchestrator.message in fresh isolated histories.",
    )
    conversation_parser.add_argument("--output", required=True)
    conversation_parser.add_argument("--config", action="append", default=[])
    conversation_parser.add_argument("--case", action="append", default=[])
    conversation_parser.add_argument("--json", action="store_true")

    subparsers.add_parser("list", help="List available benchmark task ids.")
    external_parser = subparsers.add_parser("external", help="Run optional official external benchmark harness integrations.")
    external_parser.add_argument("external_args", nargs=argparse.REMAINDER, help="Arguments forwarded to the external benchmark runner.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "conversation-acceptance":
        from swaag.benchmark.conversation_acceptance import run_conversation_acceptance
        report = run_conversation_acceptance(
            output_dir=Path(args.output),
            config_paths=[Path(path) for path in args.config],
            case_ids=args.case,
        )
        if args.json:
            print(stable_json_dumps(report, indent=2))
        else:
            print(f"canonical_conversation_passed={report['passed']}/{len(report['cases'])}")
        return 0 if report['failed'] == 0 else 1
    if args.command == "list":
        tasks = _load_tasks(None, live_subset=False)
        for task in tasks:
            print(f"{task.task_id}: {task.description}")
        return 0
    if args.command == "run":
        report = run_benchmarks(
            output_dir=Path(args.output),
            task_ids=list(args.task),
            clean=bool(args.clean),
            live_subset=False,
            use_live_model=True,
            agent_behavior_mode="cached",
        )
        if args.json:
            print(stable_json_dumps(report, indent=2))
        else:
            summary = report["summary"]
            print(f"total_tasks={summary['total_tasks']}")
            print(f"executed_tasks={summary.get('executed_tasks', summary['total_tasks'])}")
            print(f"blocked_tasks={summary.get('blocked_tasks', 0)}")
            print(f"successful_tasks={summary['successful_tasks']}")
            print(f"failed_tasks={summary['failed_tasks']}")
            print(f"false_positives={summary['false_positives']}")
        summary = report["summary"]
        if summary.get("blocked_tasks", 0):
            return 2
        return 0 if summary["failed_tasks"] == 0 and summary["false_positives"] == 0 else 1
    if args.command == "evaluate":
        from swaag.benchmark.evaluation_runner import run_full_evaluation

        report = run_full_evaluation(
            output_dir=Path(args.output),
            clean=bool(args.clean),
            functional_pytest_args=list(args.pytest_arg),
            benchmark_task_ids=list(args.task),
            live_subset=False,
            use_live_model=False,
        )
        if args.json:
            print(stable_json_dumps(report, indent=2))
        else:
            print(f"overall_percent={report['overall_percent']}")
            print(f"code_correctness_percent={report['code_correctness']['summary']['percent']}")
        return 0 if report["overall_percent"] == 100.0 else 1
    if args.command == "agent-tests":
        from swaag.benchmark.evaluation_runner import run_agent_test_category

        report = run_agent_test_category(output_dir=Path(args.output), clean=bool(args.clean))
        if args.json:
            print(stable_json_dumps(report, indent=2))
        else:
            _print_agent_test_category_cli_summary(report)
        if report["summary"].get("blocked_tasks", 0):
            return 2
        return (
            0
            if report["summary"].get("failed_tasks", 0) == 0
            and report["summary"].get("false_positives", 0) == 0
            else 1
        )
    if args.command == "test-categories":
        from swaag.benchmark.evaluation_runner import run_test_category_evaluation

        report = run_test_category_evaluation(
            output_dir=Path(args.output),
            clean=bool(args.clean),
            functional_pytest_args=list(args.pytest_arg) or None,
        )
        if args.json:
            print(stable_json_dumps(report, indent=2))
        else:
            print(f"code_correctness_binary_result={'passed' if report['code_correctness_binary_passed'] else 'failed'}")
            print(f"code_correctness_percent={report['code_correctness']['summary']['percent']}")
            print(f"agent_test_ran={report['agent_test_ran']}")
            if report.get("agent_test"):
                _print_agent_test_category_cli_summary(report["agent_test"])
            if report.get("skip_reason"):
                print(f"skip_reason={report['skip_reason']}")
        if not report["code_correctness_binary_passed"]:
            return 1
        agent_summary = (report.get("agent_test") or {}).get("summary", {})
        if agent_summary.get("blocked_tasks", 0):
            return 2
        return (
            0
            if agent_summary.get("failed_tasks", 0) == 0
            and agent_summary.get("false_positives", 0) == 0
            else 1
        )
    if args.command == "manual-validation":
        from swaag.manual_validation.runner import run_manual_validation

        report = run_manual_validation(
            output_dir=Path(args.output),
            clean=bool(args.clean),
            benchmark_task_ids=list(args.task) or None,
            validation_subset=bool(args.validation_subset),
            model_base_url=args.model_base_url,
            assistant_model_base_url=args.assistant_model_base_url,
            assistant_model_profile=args.assistant_model_profile,
            timeout_seconds=args.timeout_seconds,
            task_timeout_seconds=args.task_timeout_seconds,
            connect_timeout_seconds=args.connect_timeout_seconds,
            model_profile=args.model_profile,
            structured_output_mode=args.structured_output_mode,
            progress_poll_seconds=args.progress_poll_seconds,
            seeds=_parse_seed_list(args.seeds, default=get_documented_final_live_benchmark_recommendation().seeds) if args.seeds else None,
        )
        if args.json:
            print(stable_json_dumps(report, indent=2))
        else:
            print("manual_validation_not_test_category=true")
            print(f"percent={report['percent']}")
            print(f"task_count={report['summary']['total_tasks']}")
        if report["summary"].get("blocked_tasks", 0):
            return 2
        return 0 if report["summary"].get("failed_tasks", 0) == 0 and report["summary"].get("false_positives", 0) == 0 else 1
    if args.command == "context-order":
        from swaag.benchmark.context_order import DEFAULT_UTILIZATIONS, run_context_order_benchmark
        report = run_context_order_benchmark(
            config=_live_experiment_config(
                model_base_url=args.model_base_url,
                timeout_seconds=args.timeout_seconds,
            ),
            utilizations=list(args.utilization) or DEFAULT_UTILIZATIONS,
            seed=int(args.seed),
            output_path=Path(args.output),
            working_context_limit=args.working_context_limit,
            positions=list(args.position) or ("early", "middle", "late"),
        )
        if args.json:
            print(stable_json_dumps(report, indent=2))
        else:
            print(f"passed={report['passed']}/{report['total']}")
            for position, values in report["by_position"].items():
                print(f"{position}={values['passed']}/{values['completed']}")
            print(f"output={args.output}")
        return 0 if report["passed"] == report["total"] else 1
    if args.command == "context-layout":
        from swaag.benchmark.context_layout import (
            DEFAULT_UTILIZATIONS,
            run_context_layout_benchmark,
        )

        report = run_context_layout_benchmark(
            config=_live_experiment_config(
                model_base_url=args.model_base_url,
                timeout_seconds=args.timeout_seconds,
            ),
            utilizations=list(args.utilization) or DEFAULT_UTILIZATIONS,
            seed=int(args.seed),
            output_path=Path(args.output),
            working_context_limit=args.working_context_limit,
            rotations=list(args.rotation) or None,
        )
        if args.json:
            print(stable_json_dumps(report, indent=2))
        else:
            print(f"passed={report['passed']}/{report['total']}")
            for field, values in report["by_field"].items():
                print(f"{field}={values['passed']}/{values['completed']}")
            print(f"output={args.output}")
        return 0 if report["passed"] == report["total"] else 1
    if args.command == "constraint-decoding":
        from swaag.benchmark.constraint_decoding import run_constraint_decoding_benchmark

        report = run_constraint_decoding_benchmark(
            config=_live_experiment_config(
                model_base_url=args.model_base_url,
                timeout_seconds=args.timeout_seconds,
            ),
            output_path=Path(args.output),
            seeds=_parse_seed_list(args.seeds, default=(17, 42, 91)),
            repetitions_per_seed=int(args.repetitions_per_seed),
            case_ids=list(args.case),
            resume=bool(args.resume),
        )
        if args.json:
            print(stable_json_dumps(report, indent=2))
        else:
            print(
                f"structurally_valid={report['structurally_valid']}/{report['completed_calls']} "
                f"({report['structural_valid_percent']}%)"
            )
            print(
                f"semantic_passed={report['semantic_passed']}/{report['completed_calls']} "
                f"({report['semantic_pass_percent']}%)"
            )
            print(f"output={args.output}")
        return 0 if report["complete"] and report["structurally_valid"] == report["planned_calls"] else 1

    if args.command == "orchestration-live-matrix":
        from swaag.benchmark.orchestration_live_matrix import run_live_orchestration_matrix

        report = run_live_orchestration_matrix(
            output_dir=Path(args.output),
            base_url=str(args.base_url),
            timeout_seconds=float(args.timeout_seconds),
            case_ids=list(args.case),
            clean=bool(args.clean),
        )
        if args.json:
            print(stable_json_dumps(report, indent=2))
        else:
            print(f"passed={report['passed']}/{report['total']}")
            for result in report["results"]:
                print(f"{result['case_id']}={'passed' if result['passed'] else 'failed'}")
            print(f"output={Path(args.output) / 'orchestration_live_matrix_results.json'}")
        return 0 if report["complete"] and report["passed"] == report["total"] else 1

    if args.command == "orchestration-live":
        from swaag.benchmark.orchestration_live import run_live_orchestration_benchmark

        report = run_live_orchestration_benchmark(
            output_dir=Path(args.output),
            base_url=str(args.base_url),
            timeout_seconds=float(args.timeout_seconds),
            clean=bool(args.clean),
        )
        if args.json:
            print(stable_json_dumps(report, indent=2))
        else:
            print(f"passed={report['passed']}")
            print(f"elapsed_seconds={report['elapsed_seconds']:.3f}")
            if report["error"]:
                print(f"error={report['error']}")
            print(
                f"output={Path(args.output) / 'orchestration_live_results.json'}"
            )
        return 0 if report["passed"] else 1

    if args.command == "orchestration-scheduler":
        from swaag.benchmark.orchestration_scheduler import (
            run_orchestration_scheduler_benchmark,
        )

        report = run_orchestration_scheduler_benchmark(
            output_dir=Path(args.output),
            case_ids=list(args.case),
            clean=bool(args.clean),
        )
        if args.json:
            print(stable_json_dumps(report, indent=2))
        else:
            print(f"passed={report['passed']}/{report['total']}")
            for result in report["results"]:
                print(
                    f"{result['case_id']}="
                    f"{'passed' if result['passed'] else 'failed'}"
                )
            print(
                f"output={Path(args.output) / 'orchestration_scheduler_results.json'}"
            )
        return 0 if report["complete"] and report["all_passed"] else 1

    if args.command == "backend-scheduling":
        from swaag.benchmark.backend_scheduling import run_backend_scheduling_benchmark

        report = run_backend_scheduling_benchmark(
            output_dir=Path(args.output),
            endpoint=str(args.endpoint),
            model=str(args.model),
            metrics_url=str(args.metrics_url),
            long_prompt_repetitions=int(args.long_prompt_repetitions),
            long_max_tokens=int(args.long_max_tokens),
            short_max_tokens=int(args.short_max_tokens),
            short_submit_delay_seconds=float(args.short_submit_delay_seconds),
            scheduler_sample_delay_seconds=float(args.scheduler_sample_delay_seconds),
            timeout_seconds=float(args.timeout_seconds),
            clean=bool(args.clean),
        )
        if args.json:
            print(stable_json_dumps(report, indent=2))
        else:
            print(f"transport_succeeded={report['transport_succeeded']}")
            print(f"long_ttft_seconds={report['long'].get('ttft_seconds')}")
            print(f"short_ttft_seconds={report['short'].get('ttft_seconds')}")
            print(f"short_finished_before_long={report['short_finished_before_long']}")
            print(f"short_first_token_before_long_finished={report['short_first_token_before_long_finished']}")
            print(f"interactive_overlap_observed={report['interactive_overlap_observed']}")
            print(f"short_serialized_behind_long={report['short_serialized_behind_long']}")
            print(f"scheduler_peak_running={report['scheduler_peak_running']}")
            print(f"scheduler_peak_waiting={report['scheduler_peak_waiting']}")
            print(f"scheduler_concurrency_observed={report['scheduler_concurrency_observed']}")
            print(f"overlap_seconds={report['overlap_seconds']}")
            print(f"output={Path(args.output) / 'backend_scheduling_results.json'}")
        return 0 if report["passed"] else 1

    if args.command == "tool-strategy":
        from swaag.benchmark.tool_strategy import run_tool_strategy_benchmark

        report = run_tool_strategy_benchmark(
            config=_live_experiment_config(
                model_base_url=args.model_base_url,
                timeout_seconds=args.timeout_seconds,
            ),
            output_dir=Path(args.output),
            task_ids=list(args.task),
            strategy_names=list(args.strategy),
            clean=bool(args.clean),
        )
        if args.json:
            print(stable_json_dumps(report, indent=2))
        else:
            print(f"passed={report['passed']}/{report['total']}")
            for strategy, values in report["by_strategy"].items():
                print(f"{strategy}={values['passed']}/{values['total']}")
            print(f"output={Path(args.output) / 'tool_strategy_results.json'}")
        return 0 if report["passed"] == report["total"] else 1
    if args.command == "attachment-context":
        from swaag.benchmark.attachment_context import (
            run_attachment_context_benchmark,
        )

        report = run_attachment_context_benchmark(
            output_dir=Path(args.output),
            config=_live_experiment_config(
                model_base_url=args.model_base_url,
                timeout_seconds=args.timeout_seconds,
            ),
            case_ids=list(args.case),
            clean=bool(args.clean),
        )
        if args.json:
            print(stable_json_dumps(report, indent=2))
        else:
            print(f"passed={report['passed']}/{report['total']}")
            for result in report["results"]:
                print(
                    f"{result['case_id']}="
                    f"{'passed' if result['verification']['passed'] else 'failed'}"
                )
            print(
                f"output={Path(args.output) / 'attachment_context_results.json'}"
            )
        return 0 if report["passed"] == report["total"] else 1
    if args.command == "compaction-preservation":
        from swaag.benchmark.compaction_preservation import (
            run_compaction_preservation_benchmark,
        )

        report = run_compaction_preservation_benchmark(
            config=_live_experiment_config(
                model_base_url=args.model_base_url,
                timeout_seconds=args.timeout_seconds,
            ),
            cycles=int(args.cycles),
            output_path=Path(args.output),
            resume=bool(args.resume),
        )
        if args.json:
            print(stable_json_dumps(report, indent=2))
        else:
            print(f"passed={report['passed']}/{report['total']}")
            print(f"cycles_completed={report['cycles_completed']}")
            print(f"output={args.output}")
        return 0 if report["complete"] and report["passed"] == report["total"] else 1
    if args.command == "context-engineering":
        from swaag.benchmark.context_engineering import (
            run_context_engineering_benchmark,
        )

        report = run_context_engineering_benchmark(
            output_dir=Path(args.output),
            config=_live_experiment_config(
                model_base_url=args.model_base_url,
                timeout_seconds=args.timeout_seconds,
            ),
            case_ids=list(args.case),
            clean=bool(args.clean),
        )
        if args.json:
            print(stable_json_dumps(report, indent=2))
        else:
            print(f"passed={report['passed']}/{report['total']}")
            for result in report["results"]:
                print(
                    f"{result['case_id']}="
                    f"{'passed' if result['verification']['passed'] else 'failed'}"
                )
            print(
                f"output={Path(args.output) / 'context_engineering_results.json'}"
            )
        return 0 if report["complete"] and report["passed"] == report["total"] else 1
    if args.command == "long-task-restart":
        from swaag.benchmark.long_task_restart import run_long_task_restart_benchmark

        config = _live_experiment_config(
            model_base_url=args.model_base_url,
            timeout_seconds=args.timeout_seconds,
        )
        report = run_long_task_restart_benchmark(
            output_dir=Path(args.output),
            config=config,
            unrelated_turn_pairs=int(args.unrelated_turn_pairs),
            clean=bool(args.clean),
        )
        if args.json:
            print(stable_json_dumps(report, indent=2))
        else:
            print(f"passed={report['passed']} unrelated_turn_pairs={report['unrelated_turn_pairs']}")
            print(f"output={Path(args.output) / 'long_task_restart_results.json'}")
        return 0 if report["passed"] else 1

    if args.command == "long-horizon-context":
        from swaag.benchmark.long_horizon_context import run_long_horizon_context_benchmark

        report = run_long_horizon_context_benchmark(
            output_dir=Path(args.output),
            config=_live_experiment_config(
                model_base_url=args.model_base_url,
                timeout_seconds=args.timeout_seconds,
            ),
            cycles=int(args.cycles),
            overflow_trials=int(args.overflow_trials),
            clean=bool(args.clean),
        )
        if args.json:
            print(stable_json_dumps(report, indent=2))
        else:
            for name, row in report["dimensions"].items():
                print(f"{name}={row['passed']}/{row['total']}")
            print(f"output={Path(args.output) / 'long_horizon_context_results.json'}")
        return 0 if report["complete"] and report["all_dimensions_passed"] else 1

    if args.command == "process-restart-delayed":
        from swaag.benchmark.process_restart_delayed import (
            run_process_restart_delayed_relevance_benchmark,
        )

        report = run_process_restart_delayed_relevance_benchmark(
            output_dir=Path(args.output),
            config=_live_experiment_config(
                model_base_url=args.model_base_url,
                timeout_seconds=args.timeout_seconds,
            ),
            clean=bool(args.clean),
        )
        if args.json:
            print(stable_json_dumps(report, indent=2))
        else:
            print(f"passed={report['passed']}")
            print(f"different_process={report['different_process']}")
            print(f"output={Path(args.output) / 'process_restart_delayed_relevance.json'}")
        return 0 if report["passed"] else 1

    if args.command == "process-restart-multisource":
        from swaag.benchmark.process_restart_multisource import run_process_restart_multisource_benchmark
        report = run_process_restart_multisource_benchmark(
            output_dir=Path(args.output),
            config=_live_experiment_config(
                model_base_url=args.model_base_url,
                timeout_seconds=args.timeout_seconds,
            ),
            clean=bool(args.clean),
        )
        if args.json:
            print(stable_json_dumps(report, indent=2))
        else:
            print(f"passed={report['passed']}")
            print(f"different_process={report['different_process']}")
            print(f"output={Path(args.output) / 'process_restart_multisource.json'}")
        return 0 if report["passed"] else 1

    if args.command == "process-restart-chain":
        from swaag.benchmark.process_restart_chain import run_process_restart_chain_benchmark
        report = run_process_restart_chain_benchmark(
            output_dir=Path(args.output),
            config=_live_experiment_config(model_base_url=args.model_base_url, timeout_seconds=args.timeout_seconds),
            clean=bool(args.clean),
        )
        if args.json:
            print(stable_json_dumps(report, indent=2))
        else:
            print(f"passed={report['passed']}")
            print(f"distinct_processes={report['distinct_processes']}")
        return 0 if report["passed"] else 1

    if args.command == "process-restart-supersession":
        from swaag.benchmark.process_restart_supersession import run_process_restart_supersession_benchmark
        report = run_process_restart_supersession_benchmark(
            output_dir=Path(args.output),
            config=_live_experiment_config(model_base_url=args.model_base_url, timeout_seconds=args.timeout_seconds),
            clean=bool(args.clean),
        )
        if args.json:
            print(stable_json_dumps(report, indent=2))
        else:
            print(f"passed={report['passed']}")
            print(f"different_process={report['different_process']}")
        return 0 if report["passed"] else 1

    if args.command == "process-restart-cross-source-supersession":
        from swaag.benchmark.process_restart_cross_source_supersession import run_process_restart_cross_source_supersession_benchmark
        report = run_process_restart_cross_source_supersession_benchmark(
            output_dir=Path(args.output),
            config=_live_experiment_config(model_base_url=args.model_base_url, timeout_seconds=args.timeout_seconds),
            clean=bool(args.clean),
        )
        if args.json: print(stable_json_dumps(report, indent=2))
        else: print(f"passed={report['passed']}")
        return 0 if report["passed"] else 1

    if args.command == "small-context-stress":
        from swaag.benchmark.small_context_stress import run_small_context_stress_benchmark

        report = run_small_context_stress_benchmark(
            output_dir=Path(args.output),
            base_url=str(args.base_url),
            expected_context_limit=int(args.expected_context_limit),
            case_ids=list(args.case),
            clean=bool(args.clean),
        )
        if args.json:
            print(stable_json_dumps(report, indent=2))
        else:
            print(f"passed={report['passed']}/{report['total']} context={report['actual_context_limit']}")
            for result in report["results"]:
                print(f"{result['case_id']}={'passed' if result['passed'] else 'failed'}")
            print(f"output={Path(args.output) / 'small_context_stress_results.json'}")
        return 0 if report["complete"] and report["passed"] == report["total"] else 1

    if args.command == "completion-evaluation":
        from swaag.benchmark.completion_evaluation import (
            run_completion_evaluation_benchmark,
        )

        config = _live_experiment_config(
            model_base_url=args.model_base_url,
            timeout_seconds=args.timeout_seconds,
        )
        report = run_completion_evaluation_benchmark(
            output_dir=Path(args.output),
            config=config,
            case_ids=list(args.case),
            clean=bool(args.clean),
        )
        if args.json:
            print(stable_json_dumps(report, indent=2))
        else:
            print(f"passed={report['passed']}/{report['total']}")
            for result in report["results"]:
                print(f"{result['case_id']}={'passed' if result['passed'] else 'failed'}")
            print(f"output={Path(args.output) / 'completion_evaluation_results.json'}")
        return 0 if report["complete"] and report["passed"] == report["total"] else 1


    if args.command == "response-presentation":
        from swaag.benchmark.response_presentation import (
            run_response_presentation_benchmark,
        )

        config = _live_experiment_config(
            model_base_url=args.model_base_url,
            timeout_seconds=args.timeout_seconds,
        )
        report = run_response_presentation_benchmark(
            output_dir=Path(args.output),
            config=config,
            strategy_names=list(args.strategy),
            clean=bool(args.clean),
        )
        if args.json:
            print(stable_json_dumps(report, indent=2))
        else:
            print(f"passed={report['passed']}/{report['total']}")
            for result in report["results"]:
                print(
                    f"{result['strategy']}="
                    f"{'passed' if result['verification']['passed'] else 'failed'}"
                )
            print(
                f"output={Path(args.output) / 'response_presentation_results.json'}"
            )
        return 0 if report["complete"] and report["passed"] == report["total"] else 1
    if args.command == "response-length":
        from swaag.benchmark.response_length import run_response_length_benchmark

        report = run_response_length_benchmark(
            output_dir=Path(args.output),
            config=_live_experiment_config(
                model_base_url=args.model_base_url,
                timeout_seconds=args.timeout_seconds,
            ),
            case_names=list(args.case),
            clean=bool(args.clean),
        )
        if args.json:
            print(stable_json_dumps(report, indent=2))
        else:
            print(f"passed={report['passed']}/{report['total']}")
            for result in report["results"]:
                print(f"{result['case']}={result['word_count']} words ({'passed' if result['passed'] else 'failed'})")
            print(f"output={Path(args.output) / 'response_length_results.json'}")
        return 0 if report["complete"] and report["passed"] == report["total"] else 1

    if args.command == "prompt-instructions":
        from swaag.benchmark.prompt_instruction_behavior import (
            run_prompt_instruction_behavior_benchmark,
        )

        config = _live_experiment_config(
            model_base_url=args.model_base_url,
            timeout_seconds=args.timeout_seconds,
        )
        report = run_prompt_instruction_behavior_benchmark(
            output_dir=Path(args.output),
            config=config,
            case_ids=list(args.case),
            clean=bool(args.clean),
        )
        if args.json:
            print(stable_json_dumps(report, indent=2))
        else:
            print(f"passed={report['passed']}/{report['total']}")
            for result in report["results"]:
                print(
                    f"{result['case_id']}="
                    f"{'passed' if result['verification']['passed'] else 'failed'}"
                )
            print(
                f"output={Path(args.output) / 'prompt_instruction_behavior_results.json'}"
            )
        return 0 if report["complete"] and report["passed"] == report["total"] else 1
    if args.command == "note-behavior":
        from swaag.benchmark.note_behavior import run_note_behavior_benchmark

        config = _live_experiment_config(
            model_base_url=args.model_base_url,
            timeout_seconds=args.timeout_seconds,
        )
        report = run_note_behavior_benchmark(
            output_dir=Path(args.output),
            config=config,
            case_ids=list(args.case),
            clean=bool(args.clean),
        )
        if args.json:
            print(stable_json_dumps(report, indent=2))
        else:
            print(f"passed={report['passed']}/{report['total']}")
            for result in report["results"]:
                print(
                    f"{result['case_id']}="
                    f"{'passed' if result['verification']['passed'] else 'failed'}"
                )
            print(f"output={Path(args.output) / 'note_behavior_results.json'}")
        return 0 if report["complete"] and report["passed"] == report["total"] else 1
    if args.command == "instruction-following":
        from swaag.benchmark.instruction_following import (
            run_instruction_following_benchmark,
        )

        config = _live_experiment_config(
            model_base_url=args.model_base_url,
            timeout_seconds=args.timeout_seconds,
        )
        report = run_instruction_following_benchmark(
            output_dir=Path(args.output),
            config=config,
            case_ids=list(args.case),
            clean=bool(args.clean),
        )
        if args.json:
            print(stable_json_dumps(report, indent=2))
        else:
            print(
                "instruction_success="
                f"{report['instruction_success']}/{report['total']}"
            )
            print(
                "constraint_success="
                f"{report['constraint_success']}/{report['total_constraints']}"
            )
            for result in report["results"]:
                print(
                    f"{result['case_id']}="
                    f"{'passed' if result['verification']['passed'] else 'failed'}"
                )
            print(
                f"output={Path(args.output) / 'instruction_following_results.json'}"
            )
        return (
            0
            if report["complete"]
            and report["instruction_success"] == report["total"]
            else 1
        )
    if args.command == "autonomy-behavior":
        from swaag.benchmark.autonomy_behavior import (
            run_autonomy_behavior_benchmark,
        )

        config = _live_experiment_config(
            model_base_url=args.model_base_url,
            timeout_seconds=args.timeout_seconds,
        )
        report = run_autonomy_behavior_benchmark(
            output_dir=Path(args.output),
            config=config,
            case_ids=list(args.case),
            clean=bool(args.clean),
        )
        if args.json:
            print(stable_json_dumps(report, indent=2))
        else:
            print(f"passed={report['passed']}/{report['total']}")
            print(f"blocked={report['blocked']}")
            for result in report["results"]:
                outcome = (
                    "blocked"
                    if result["execution_blocked"]
                    else "passed"
                    if result["passed"]
                    else "failed"
                )
                print(f"{result['case_id']}={outcome}")
            print(
                f"output={Path(args.output) / 'autonomy_behavior_results.json'}"
            )
        if report["blocked"]:
            return 2
        return 0 if report["complete"] and report["passed"] == report["total"] else 1
    if args.command == "communication-routing":
        from swaag.benchmark.communication_routing import (
            run_communication_routing_benchmark,
        )

        config = _live_experiment_config(
            model_base_url=args.model_base_url,
            timeout_seconds=args.timeout_seconds,
        )
        report = run_communication_routing_benchmark(
            output_dir=Path(args.output),
            config=config,
            assistant_model_base_url=args.assistant_model_base_url,
            case_ids=list(args.case),
            clean=bool(args.clean),
        )
        if args.json:
            print(stable_json_dumps(report, indent=2))
        else:
            print(f"passed={report['passed']}/{report['total']}")
            print(f"routing_correct={report['routing_correct']}/{report['total']}")
            print(f"escalation_recall={report['escalation_recall']}")
            print(
                "non_escalation_specificity="
                f"{report['non_escalation_specificity']}"
            )
            for result in report["results"]:
                print(
                    f"{result['case_id']}="
                    f"{'passed' if result['verification']['passed'] else 'failed'}"
                )
            print(
                f"output={Path(args.output) / 'communication_routing_results.json'}"
            )
        return 0 if report["complete"] and report["passed"] == report["total"] else 1
    if args.command == "external":
        forwarded = list(args.external_args)
        if forwarded and forwarded[0] == "--":
            forwarded = forwarded[1:]
        return external_benchmarks.main(forwarded)
    raise SystemExit(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
