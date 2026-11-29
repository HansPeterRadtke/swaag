"""No-model frozen original first-party function task and independent oracle tests."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from scripts.demos import nov29_native_broker_original_oneuse as script
from scripts.demos.verify_nov29_native_broker_original_oneuse import check
from scripts.demos import verify_nov29_native_broker_original_oneuse as verifier_module


@pytest.fixture(autouse=True)
def _test_private_source_is_not_the_owner_network(monkeypatch):
    monkeypatch.setenv('SWAAG_BROKERED_NATIVE_MODEL_URL','http://10.9.1.7:14833')
    monkeypatch.setattr(script,'URL','http://10.9.1.7:14833/v1')
    monkeypatch.setattr(verifier_module,'URL','http://10.9.1.7:14833/v1')


def source_repo(tmp_path: Path) -> Path:
    repo=tmp_path/'source';repo.mkdir()
    upstream=Path(__file__).resolve().parents[1]
    for file in script.SOURCE_FILES:
        target=repo/file;target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes((upstream/file).read_bytes())
    subprocess.run(['git','init','-q',str(repo)],check=True)
    subprocess.run(['git','-C',str(repo),'config','user.name','Test'],check=True)
    subprocess.run(['git','-C',str(repo),'config','user.email','test@invalid.example'],check=True)
    subprocess.run(['git','-C',str(repo),'add','src'],check=True)
    subprocess.run(['git','-C',str(repo),'commit','-qm','Frozen synthetic-only original'],check=True)
    return repo


def test_frozen_task_is_new_immutable_source_and_only_a_calculator(tmp_path,monkeypatch):
    repo=source_repo(tmp_path); evidence=tmp_path/'private-evidence'
    m=script.prepare(repo,evidence)
    assert m['source_revision']==script.git(repo,'rev-parse','HEAD')
    assert m['native_function_name']=='calculator'
    assert len(m['source_sha256'])==len(script.SOURCE_FILES)
    assert '17 + 25' in (evidence/'task.txt').read_text()
    assert (evidence/'config.toml').read_text().count('allow_side_effect_tools = false')==1
    assert not (evidence/'.one_use_started.json').exists()
    assert script.verify_preflight(repo,evidence)==m
    monkeypatch.delenv(script.OPT_IN,raising=False)
    with pytest.raises(ValueError,match='opt-in absent'):
        script.run_one(repo,evidence,'rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa')
    assert not (evidence/'.one_use_started.json').exists()
    with pytest.raises(FileNotFoundError):
        check(repo,evidence)


def test_original_one_use_refuses_mutated_source_config_and_prior_effect(tmp_path):
    repo=source_repo(tmp_path);evidence=tmp_path/'private'
    script.prepare(repo,evidence)
    (evidence/'config.toml').write_text((evidence/'config.toml').read_text().replace(
        'allow_side_effect_tools = false','allow_side_effect_tools = true'))
    with pytest.raises(ValueError,match='manifest changed'):
        script.verify_preflight(repo,evidence)
    # A separate fresh original cannot repeat a model effect after its marker.
    second=tmp_path/'second-private';script.prepare(repo,second)
    (second/'.one_use_started.json').write_text('"possible_sent"\n')
    with pytest.raises(ValueError,match='never replay'):
        script.verify_preflight(repo,second)


def test_original_genuine_source_is_byte_pinned_even_when_an_other_agent_changes_file(tmp_path):
    repo=source_repo(tmp_path);evidence=tmp_path/'private'
    script.prepare(repo,evidence)
    target=repo/script.SOURCE_FILES[0]
    target.write_text(target.read_text()+'\n# New dirty source from another worker\n')
    with pytest.raises(ValueError,match='dirty source'):
        script.verify_preflight(repo,evidence)
    assert not (evidence/'.one_use_started.json').exists()


def test_entire_native_original_simulated_http_execution_and_exact_independent_oracle(
    tmp_path,monkeypatch,
):
    """Synthetic generation only; authentic HTTP parser + registry + original history."""
    from swaag.native_loopback_agent import NativeBrokerAdmission
    from tests.test_native_loopback_agent import local_native_provider
    from scripts.demos import verify_nov29_native_broker_original_oneuse as oracle
    from swaag.native_broker_agent import _OWNER
    repo=source_repo(tmp_path)
    with local_native_provider() as (base,server):
        # Constrain this single synthetic test to a new local HTTP source while
        # the actual broker endpoint identity remains hard-pinned in production.
        monkeypatch.setattr(script,'MODEL',server.model_alias)
        monkeypatch.setattr(script,'URL',base+'/v1')
        monkeypatch.setattr('swaag.native_loopback_agent._broker_private_native_root',lambda:base)
        monkeypatch.setattr(oracle,'MODEL',server.model_alias)
        monkeypatch.setattr(oracle,'URL',base+'/v1')
        permit=NativeBrokerAdmission(
            owner=_OWNER,lease_id='rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
            model_alias=server.model_alias,base_url=base,verified_at='synthetic_local_http_only')
        import swaag.native_broker_agent as adapter
        monkeypatch.setattr(adapter,'verify_shared_broker_admission',lambda *args,**kwargs:permit)
        monkeypatch.setattr(script,'verify_shared_broker_admission',lambda *args,**kwargs:permit)
        monkeypatch.setattr('swaag.native_loopback_agent._native_model_root',lambda *args,**kwargs:base)
        evidence=tmp_path/'private-original'
        script.prepare(repo,evidence)
        monkeypatch.setenv(script.OPT_IN,'1')
        assert script.run_one(repo,evidence,permit.lease_id)==0
        assert server.http_completions==2
        outcome=oracle.check(repo,evidence)
        assert outcome['status']=='verified_first_pass',outcome['checks']
        assert outcome['passed']==outcome['total']
        assert outcome['input_roles']==[['system','user'],['system','user','assistant','tool']]
        assert outcome['model_request_count']==2
        assert outcome['no_model_or_tool_execution_by_verifier'] is True
        assert server.http_completions==2
        with pytest.raises(ValueError,match='never replay'):
            script.verify_preflight(repo,evidence)
