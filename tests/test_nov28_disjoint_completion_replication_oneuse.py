"""A distinct model input and source manifest cannot silently replay an earlier run."""
from __future__ import annotations

from pathlib import Path
import subprocess

import pytest

from scripts.demos import nov28_ast_reliability_oneuse as base
from scripts.demos import nov28_disjoint_completion_oneuse as first
from scripts.demos import nov28_disjoint_completion_replication_oneuse as second


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / 'source'; repo.mkdir()
    for name, count in zip(second.SOURCES, (5,2)):
        file = repo / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text('\n'.join(f'def test_case_{index}(): pass' for index in range(count))+'\n')
    subprocess.run(['git','init','-q',str(repo)],check=True)
    subprocess.run(['git','-C',str(repo),'add','tests'],check=True)
    subprocess.run(['git','-C',str(repo),'-c','user.name=OneUse',
                    '-c','user.email=oneuse@example.invalid','commit','-qm','freeze'],check=True)
    return repo


def test_second_distinct_source_model_config_and_manifest_are_frozen(tmp_path):
    repo=_repo(tmp_path);folder=tmp_path/'private'
    original_pair=first.SOURCES
    original_seed=first._config_addition
    with second.scenario():
        with first.scenario():
            m=base.prepare(repo,folder)
            assert m['schema']==second.SCHEMA_ID
            assert tuple(m['sources'])==second.SOURCES
            assert m['controlled_error']==second.MISSING
            assert m['model_call_count_during_prepare']==0
            assert base.preflight(repo,folder)==m
            text=(folder/'config.toml').read_text()
            assert 'seed = 20261130' in text
            assert 'completion_structured_decision_schema = true' in text
            task=(folder/'task.txt').read_text()
            assert all(name in task for name in second.SOURCES)
            assert second.MISSING in task
            assert 'tests/test_model_context_limit.py' not in task
            assert 'tests/test_tokens.py' not in task
            assert not (folder/'.one_use_started.json').exists()
            with pytest.raises(ValueError,match='fresh private'):
                base.prepare(repo,folder)
    assert first.SOURCES==original_pair
    assert first._config_addition==original_seed


def test_second_task_marker_is_immutable_and_prevents_replaying(tmp_path):
    repo=_repo(tmp_path);folder=tmp_path/'private'
    with second.scenario():
        with first.scenario():
            base.prepare(repo,folder)
            (folder/'.one_use_started.json').write_text('{}')
            with pytest.raises(ValueError,match='effects may have occurred'):
                base.preflight(repo,folder)


def test_distinct_second_source_pair_does_not_match_first_scenario(tmp_path):
    repo=_repo(tmp_path)
    with second.scenario():
        with first.scenario():
            m=base.source_checks(repo)
            assert set(m)==set(second.SOURCES)
            assert set(m).isdisjoint({
                'tests/test_model_context_limit.py',
                'tests/test_tokens.py',
                'tests/test_history_replay.py',
                'tests/test_control_authority.py',
            })
