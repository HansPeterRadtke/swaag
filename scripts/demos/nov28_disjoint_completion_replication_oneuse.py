#!/usr/bin/env python3
"""Second independent, source-backed, one-use test of disjoint completion mode.

Uses a distinct source pair, a different nonexistent path, model seed, frozen
manifest identity and original session. Reuses the first qualified one-use
harness without replaying any earlier task, raw event or provider action.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from scripts.demos import nov28_disjoint_completion_oneuse as first

SOURCES = (
    "tests/test_model_tokenization_transport.py",
    "tests/test_model_thinking_policy.py",
)
MISSING = "tests/test_legacy_tokenizer_roles_before_native_20261021.py"
SCHEMA_ID = "swaag-core-disjoint-completion-replication-v1"
OPTIN = "SWAAG_NOV28_DISJOINT_COMPLETION_REPLICATION_ONCE"
SESSION_NAME = "disjoint-completion-native-tokenizer-second-holdout"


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

        def new_config(text: str) -> str:
            result = old_config_addition(text)
            original_seed = "seed = 20261129\n"
            if result.count(original_seed) != 1:
                raise ValueError("The approved prior benchmark seed declaration changed")
            return result.replace(original_seed, "seed = 20261130\n")

        first._config_addition = new_config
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
