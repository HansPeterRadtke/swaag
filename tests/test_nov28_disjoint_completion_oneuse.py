"""New fixed-input model experiment cannot mutate or replay earlier experiments."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from scripts.demos import nov28_ast_reliability_oneuse as prior
from scripts.demos import nov28_disjoint_completion_oneuse as current


def _repo(tmp_path: Path) -> Path:
    repo=tmp_path/"source";repo.mkdir()
    for name, count in zip(current.SOURCES, (3,6)):
        path=repo/name;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text("\n".join(f"def test_new_{i}(): pass" for i in range(count))+"\n")
    subprocess.run(["git","init","-q",str(repo)],check=True)
    subprocess.run(["git","-C",str(repo),"add","tests"],check=True)
    subprocess.run(["git","-C",str(repo),"-c","user.name=Proof",
                    "-c","user.email=proof@example.invalid","commit","-qm","freeze"],check=True)
    return repo


def test_fresh_new_experiment_frozen_and_preflighted_without_backend_effect(tmp_path):
    repo=_repo(tmp_path)
    root=tmp_path/"private"
    old_settings=(prior.SOURCES,prior.MISSING,prior.SCHEMA_ID,prior.OPTIN,prior.SESSION_NAME)
    with current.scenario():
        assert prior.SOURCES==current.SOURCES
        assert prior.MISSING==current.MISSING
        assert prior.SCHEMA_ID==current.SCHEMA_ID
        manifest=prior.prepare(repo,root)
        assert manifest["schema"]==current.SCHEMA_ID
        assert list(manifest["sources"])==list(current.SOURCES)
        assert [x["test_declarations"] for x in manifest["sources"].values()]==[3,6]
        assert manifest["model_call_count_during_prepare"]==0
        assert prior.preflight(repo,root)==manifest
        assert 'completion_structured_decision_schema = true' in (root/'config.toml').read_text()
        assert current.MISSING in (root/'task.txt').read_text()
        assert not (root/'.one_use_started.json').exists()
        with pytest.raises(ValueError,match="fresh private"):
            prior.prepare(repo,root)
    assert old_settings==(prior.SOURCES,prior.MISSING,prior.SCHEMA_ID,prior.OPTIN,prior.SESSION_NAME)
    assert not (root/'sessions').exists()
    with pytest.raises((ValueError,KeyError,OSError),match="finished|missing|source|private|run"):
        current.verify(repo,root)


def test_one_use_new_model_effect_marker_forbids_reexecution(tmp_path):
    repo=_repo(tmp_path);root=tmp_path/"private"
    with current.scenario():
        prior.prepare(repo,root)
        (root/'.one_use_started.json').write_text('{}')
        with pytest.raises(ValueError,match="effects may have occurred"):
            prior.preflight(repo,root)


def test_new_model_source_and_tool_change_is_rejected_before_launch(tmp_path):
    repo=_repo(tmp_path);root=tmp_path/"private"
    with current.scenario():
        prior.prepare(repo,root)
        (repo/current.SOURCES[0]).write_text('def test_tampered(): pass\n')
        with pytest.raises(ValueError,match="clean absolute"):
            prior.preflight(repo,root)
        subprocess.run(["git","-C",str(repo),"checkout","--","tests"],check=True)
        config=root/'config.toml'
        config.write_text(config.read_text().replace(
            'completion_structured_decision_schema = true',
            'completion_structured_decision_schema = false'))
        with pytest.raises(ValueError,match="Source/session effects may have occurred"):
            prior.preflight(repo,root)


def test_configured_scenario_restores_old_default_when_failing(tmp_path):
    original=prior.SOURCES
    with pytest.raises(RuntimeError):
        with current.scenario():
            assert prior.SOURCES!=original
            raise RuntimeError('synthetic no-effect exception')
    assert prior.SOURCES==original
