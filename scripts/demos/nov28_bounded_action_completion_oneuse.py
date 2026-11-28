#!/usr/bin/env python3
"""New source-pinned one-use agent benchmark with a bounded first JSON action.

This uses distinct source files, a distinct seed/task/session and no replay of
prior provider actions. Reuses the independently tested broker and tool guards.
The default production generation policy is untouched: the initial desired
output limit is set in this frozen, opt-in one-use task configuration only.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from scripts.demos import nov28_disjoint_completion_oneuse as first

SOURCES = (
    "tests/test_model_cache_exactness.py",
    "tests/test_tool_result_provenance.py",
)
MISSING = "tests/test_old_model_cache_context_20261020.py"
SCHEMA_ID = "swaag-core-bounded-initial-action-oneuse-v1"
OPTIN = "SWAAG_NOV28_BOUNDED_ACTION_COMPLETION_ONCE"
SESSION_NAME = "bounded-json-action-context-source-evidence-oneuse"
SEED = 20261201
INITIAL_DESIRED_OUTPUT_TOKENS = 2048


@contextmanager
def scenario() -> Iterator[None]:
    changes = {
        "SOURCES": SOURCES,
        "MISSING": MISSING,
        "SCHEMA_ID": SCHEMA_ID,
        "OPTIN": OPTIN,
        "SESSION_NAME": SESSION_NAME,
    }
    original = {name: getattr(first, name) for name in changes}
    old_config_addition = first._config_addition
    try:
        for name, value in changes.items():
            setattr(first, name, value)

        def with_scoped_action_budget(text: str) -> str:
            config = old_config_addition(text)
            old_seed = "seed = 20261129\n"
            section = "\n[runtime]\n"
            if config.count(old_seed) != 1 or config.count(section) != 1:
                raise ValueError("One-use base config no longer has expected model seed/runtime boundary")
            config = config.replace(old_seed, f"seed = {SEED}\n")
            config = config.replace(section,
                "\n[context]\n"
                f"initial_action_desired_output_tokens = {INITIAL_DESIRED_OUTPUT_TOKENS}\n"
                + section)
            return config

        first._config_addition = with_scoped_action_budget
        yield
    finally:
        first._config_addition = old_config_addition
        for name, value in original.items():
            setattr(first, name, value)


def main(argv: list[str] | None = None) -> int:
    with scenario():
        return first.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
