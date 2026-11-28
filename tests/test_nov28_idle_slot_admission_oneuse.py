"""Source-pinned new native idle-slot real-agent experiment cannot replay old ones."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from scripts.demos import nov28_idle_slot_admission_oneuse as trial
from scripts.demos import nov28_disjoint_completion_oneuse as first
from scripts.demos import nov28_ast_reliability_oneuse as base
from swaag.config import load_config


def _fake_clean_source(tmp_path: Path) -> Path:
    repo=tmp_path/'frozen-source';repo.mkdir()
    for path,count in zip(trial.SOURCES,(4,2)):
        f=repo/path
        f.parent.mkdir(parents=True,exist_ok=True)
        f.write_text('\n'.join(f'def test_slot_verification_{idx}(): pass' for idx in range(count))+'\n')
    subprocess.run(['git','init','-q',str(repo)],check=True)
    subprocess.run(['git','-C',str(repo),'add','tests'],check=True)
    subprocess.run(['git','-C',str(repo),'-c','user.name=Proof',
                    '-c','user.email=proof@example.invalid','commit','-qm','freeze'],check=True)
    return repo


def test_new_bounded_admission_task_is_distinct_source_and_never_sent_during_prepare(tmp_path):
    repo=_fake_clean_source(tmp_path);folder=tmp_path/'owner-private-trial'
    old=(first.SOURCES,first.MISSING,first.SCHEMA_ID,first.OPTIN,first.SESSION_NAME,first._config_addition)
    with trial.scenario():
        manifest=base.prepare(repo,folder)
        assert manifest['schema']==trial.SCHEMA_ID
        assert tuple(manifest['sources'])==trial.SOURCES
        assert manifest['controlled_error']==trial.MISSING
        assert manifest['model_call_count_during_prepare']==0
        assert manifest['tool_names']==['python_source_structure','calculator']
        assert trial._check_gate(repo,folder)==manifest
        config=load_config([str(folder/'config.toml')])
        assert config.model.seed==20261202
        assert config.model.llama_cpp_idle_slot_wait_seconds==75.0
        assert config.model.max_generation_wall_seconds==205.0
        assert config.context.initial_action_desired_output_tokens==2048
        assert config.runtime.completion_structured_decision_schema is True
        assert config.tools.allow_side_effect_tools is False
        assert config.tools.read_roots==[repo]
        assert not (folder/'.one_use_started.json').exists()
        assert not (folder/'sessions').exists()
        assert all(path in (folder/'task.txt').read_text() for path in trial.SOURCES)
        assert trial.MISSING in (folder/'task.txt').read_text()
        assert 'tests/test_model_cache_exactness.py' not in (folder/'task.txt').read_text()
        with pytest.raises(ValueError,match='fresh private'):
            base.prepare(repo,folder)
    assert old==(first.SOURCES,first.MISSING,first.SCHEMA_ID,first.OPTIN,first.SESSION_NAME,first._config_addition)


def test_new_one_use_original_frozen_config_is_tamper_evident(tmp_path):
    repo=_fake_clean_source(tmp_path);folder=tmp_path/'owner-private-trial'
    with trial.scenario():
        base.prepare(repo,folder)
        config=folder/'config.toml'
        content=config.read_text()
        config.write_text(content.replace('llama_cpp_idle_slot_wait_seconds = 75.0',
                                          'llama_cpp_idle_slot_wait_seconds = 0.0'))
        with pytest.raises(ValueError,match='Source/session effects may have occurred'):
            trial._check_gate(repo,folder)
        config.write_text(content)
        assert trial._check_gate(repo,folder)
        (folder/'.one_use_started.json').write_text('{}')
        with pytest.raises(ValueError,match='effects may have occurred'):
            trial._check_gate(repo,folder)


def test_source_dirty_or_other_model_seed_refuses_task_without_provider_effect(tmp_path):
    repo=_fake_clean_source(tmp_path);folder=tmp_path/'owner-private-trial'
    with trial.scenario():
        base.prepare(repo,folder)
        path=repo/trial.SOURCES[0]
        path.write_text(path.read_text()+'\ndef test_added_after_freeze():pass\n')
        with pytest.raises(ValueError,match='clean absolute'):
            trial._check_gate(repo,folder)
        subprocess.run(['git','-C',str(repo),'checkout','--','tests'],check=True)
        assert trial._check_gate(repo,folder)


def test_context_restores_original_runner_on_failure():
    before=(first.SOURCES,first.OPTIN,first._config_addition)
    with pytest.raises(RuntimeError,match='internal fixture failure'):
        with trial.scenario():
            assert first.SOURCES==trial.SOURCES
            raise RuntimeError('internal fixture failure')
    assert before==(first.SOURCES,first.OPTIN,first._config_addition)


def test_oracle_fails_if_no_real_original_session_exists(tmp_path):
    repo=_fake_clean_source(tmp_path);folder=tmp_path/'owner-private-trial'
    with trial.scenario():
        base.prepare(repo,folder)
        with pytest.raises((KeyError,ValueError,FileNotFoundError,StopIteration)):
            trial._verify_with_gate(repo,folder)
