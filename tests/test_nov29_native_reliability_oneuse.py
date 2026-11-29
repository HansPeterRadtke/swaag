"""Model-free, source-bound checks for the distinct broker-admitted agent task."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from scripts.demos import nov29_native_reliability_oneuse as challenge
from scripts.demos import nov28_core_agent_oneuse as base


def test_new_task_is_separate_from_prior_oneuse_and_has_real_sources():
    assert challenge.SOURCES != base.SOURCES
    assert challenge.MISSING != base.MISSING
    assert challenge.RUN_OPT_IN != base.RUN_OPT_IN
    for name, required in challenge.SOURCES.items():
        source = Path(name)
        assert source.is_file() and not source.is_symlink()
        tree = ast.parse(source.read_bytes())
        functions = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
        assert required in functions
    assert not Path(challenge.MISSING).exists()


def test_new_user_input_restricts_tools_and_does_not_disclose_oracle_count():
    original = base.SOURCES
    assert list(challenge.SOURCES) != list(original)
    prompt = challenge.task_text({name: {"test_functions": 123} for name in challenge.SOURCES})
    assert all(name in prompt for name in challenge.SOURCES)
    assert challenge.MISSING in prompt
    assert "read_file" in prompt and "list_files" in prompt and "calculator" in prompt
    assert "No shell" in prompt and "file writes" in prompt
    assert "123" not in prompt


def test_new_task_requires_its_own_explicit_one_use_optin(monkeypatch):
    original = (base.SOURCES, base.MISSING, base.RUN_OPT_IN, base.task_text)
    try:
        challenge.configure()
        monkeypatch.delenv(challenge.RUN_OPT_IN, raising=False)
        assert base.RUN_OPT_IN == challenge.RUN_OPT_IN
        assert base.MISSING == challenge.MISSING
        assert base.SOURCES == challenge.SOURCES
    finally:
        base.SOURCES, base.MISSING, base.RUN_OPT_IN, base.task_text = original
