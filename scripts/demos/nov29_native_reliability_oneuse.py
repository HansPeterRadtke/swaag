#!/usr/bin/env python3
"""New immutable one-use REAL SWAAG native-roles agent challenge, not a replay.

Reuses the already source-verified broker gated agent runner, read-only tool
scope, bounded process watchdog and original source event journal. The original
November 28 challenge, source and evidence remain unchanged.
"""
from __future__ import annotations

from pathlib import Path

from scripts.demos import nov28_core_agent_oneuse as base

SOURCES = {
    "tests/test_native_tool_messages.py":
        "test_real_hash_linked_source_event_array_serializes_native_assistant_and_exact_provider_tool_messages",
    "tests/test_model_inference_transport_uncertainty.py":
        "test_transport_failure_after_possible_model_post_never_auto_replays_any_completion",
}
MISSING = "tests/test_native_provider_unknown_retry_history_20261129.py"
RUN_OPT_IN = "SWAAG_NOV29_NATIVE_RELIABILITY_NEW_ONCE"


def task_text(sources: dict) -> str:
    first, second = SOURCES
    return f'''Complete a NEW, strictly READ-ONLY developer acceptance task for
SWAAG native function-result identity and uncertain-HTTP retry suppression.
Use only the enabled read_file, list_files and calculator tools. No shell,
file writes, publishing or browser activity.

FIRST call read_file once on {MISSING}. This is a deliberately absent
file. Observe the real FilesystemError and do not retry the same missing
path. NEXT list_files on tests, using the recorded error to recover. Then
read the exact existing source files, in separate actual tool calls:
{first}
{second}

Find and name the genuine functions that check native assistant/tool IDs and
unsafe resend prevention after an uncertain network request. Count the actual
top-level Python def test_ declarations in EACH file; parametrized tests
count once. Call calculator with those two observed counts and report its
actual output. Finish with both exact source paths, the two exact function
names, the missing-file failure and recovery, observed counts, calculator
expression and verified result. Never invent a tool execution or source.
'''


def configure() -> None:
    base.SOURCES = SOURCES
    base.MISSING = MISSING
    base.RUN_OPT_IN = RUN_OPT_IN
    base.task_text = task_text


def main() -> int:
    configure()
    return base.main()


if __name__ == "__main__":
    raise SystemExit(main())
