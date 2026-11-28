"""No source replay or unbounded output in the distinct one-use task."""
from __future__ import annotations

import subprocess
from pathlib import Path
import pytest

from scripts.demos import nov28_ast_reliability_oneuse as base
from scripts.demos import nov28_disjoint_completion_oneuse as first
from scripts.demos import nov28_bounded_action_completion_oneuse as current
from swaag.config import load_config


def _repo(tmp_path: Path) -> Path:
    repo=tmp_path/'source';repo.mkdir()
    for name, count in zip(current.SOURCES, (4,2)):
        target=repo/name;target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text('\n'.join(f'def test_case_{i}(): pass' for i in range(count))+'\n')
    subprocess.run(['git','init','-q',str(repo)],check=True)
    subprocess.run(['git','-C',str(repo),'add','tests'],check=True)
    subprocess.run(['git','-C',str(repo),'-c','user.name=PrivateTest',
                    '-c','user.email=test@example.invalid','commit','-qm','frozen'],check=True)
    return repo


def test_new_one_use_profile_is_distinct_frozen_and_does_not_send_model(tmp_path):
    repo=_repo(tmp_path);folder=tmp_path/'private'
    original=(first.SOURCES,first.MISSING,first.SCHEMA_ID,first.OPTIN,first.SESSION_NAME,first._config_addition)
    with current.scenario():
        with first.scenario():
            manifest=base.prepare(repo,folder)
            assert manifest['schema']==current.SCHEMA_ID
            assert tuple(manifest['sources'])==current.SOURCES
            assert manifest['controlled_error']==current.MISSING
            assert manifest['model_call_count_during_prepare']==0
            assert base.preflight(repo,folder)==manifest
            config=load_config([str(folder/'config.toml')])
            assert config.model.seed==current.SEED
            assert config.context.initial_action_desired_output_tokens==current.INITIAL_DESIRED_OUTPUT_TOKENS
            assert config.runtime.completion_structured_decision_schema is True
            assert config.tools.enabled==['python_source_structure','calculator']
            assert config.tools.allow_side_effect_tools is False
            assert not (folder/'.one_use_started.json').exists()
            assert all(name in (folder/'task.txt').read_text() for name in current.SOURCES)
            with pytest.raises(ValueError,match='fresh private'):
                base.prepare(repo,folder)
    assert (first.SOURCES,first.MISSING,first.SCHEMA_ID,first.OPTIN,first.SESSION_NAME,first._config_addition)==original


def test_source_change_or_existing_one_use_marker_blocks_model_before_any_send(tmp_path):
    repo=_repo(tmp_path);folder=tmp_path/'private'
    with current.scenario():
        with first.scenario():
            base.prepare(repo,folder)
            (repo/current.SOURCES[0]).write_text('def test_changed(): pass\n')
            with pytest.raises(ValueError,match='clean absolute'):
                base.preflight(repo,folder)
            subprocess.run(['git','-C',str(repo),'checkout','--','tests'],check=True)
            (folder/'.one_use_started.json').write_text('{}')
            with pytest.raises(ValueError,match='effects may have occurred'):
                base.preflight(repo,folder)


def test_scenario_restores_original_config_after_error(tmp_path):
    baseline=(first.SOURCES,first._config_addition)
    with pytest.raises(RuntimeError,match='synthetic'):
        with current.scenario():
            assert first.SOURCES!=baseline[0]
            raise RuntimeError('synthetic failure before model')
    assert baseline==(first.SOURCES,first._config_addition)
