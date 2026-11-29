"""No model calls; proof of distinct immutable AST task and authority."""
from __future__ import annotations

import ast
from pathlib import Path

from scripts.demos import nov29_native_ast_fidelity_oneuse as challenge
from scripts.demos import nov28_ast_reliability_oneuse as base


def test_new_ast_challenge_is_distinct_and_source_backed():
    assert challenge.SOURCES != base.SOURCES
    assert challenge.MISSING != base.MISSING
    assert challenge.OPTIN != base.OPTIN
    assert challenge.SCHEMA_ID != base.SCHEMA_ID
    for source in challenge.SOURCES:
        path=Path(source)
        assert path.is_file() and not path.is_symlink()
        assert any(isinstance(node,ast.FunctionDef) and node.name.startswith('test_')
                   for node in ast.parse(path.read_bytes()).body)
    assert not Path(challenge.MISSING).exists()


def test_new_ast_task_safely_restores_globals_after_unit_assertion():
    originals=(base.SOURCES,base.MISSING,base.OPTIN,base.SCHEMA_ID,base.SESSION_NAME)
    try:
        challenge.configure()
        assert base.SOURCES==challenge.SOURCES
        assert base.MISSING==challenge.MISSING
        assert base.OPTIN==challenge.OPTIN
        assert base.SCHEMA_ID==challenge.SCHEMA_ID
        prompt=base.prompt_text()
        assert all(source in prompt for source in challenge.SOURCES)
        assert challenge.MISSING in prompt
        assert 'python_source_structure' in prompt
        assert 'calculator' in prompt
        assert 'Never run Python source' in prompt
    finally:
        base.SOURCES,base.MISSING,base.OPTIN,base.SCHEMA_ID,base.SESSION_NAME=originals
