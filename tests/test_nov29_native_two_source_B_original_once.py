"""This NEW source-bound original has separate files, prompts and session ID."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from scripts.demos import nov29_native_two_source_B_original_once as scenario
from scripts.demos import nov29_broker_native_two_source_oneuse as base
from scripts.demos import verify_nov29_native_two_source_B_original_once as oracle
from scripts.demos import verify_nov29_broker_native_two_source_oneuse as original_oracle


@pytest.fixture(autouse=True)
def fake_private_endpoint(monkeypatch):
    # The optional new original imports the first scenario as code reuse. Its
    # fixed constants must NEVER leak into the shared native test process or
    # rewrite the first scenario's task/user authority.
    fields=('SCHEMA','SESSION','FIRST','SECOND','TWO_SOURCES','SOURCES','OPTIN','MODEL')
    pristine={name:getattr(base,name) for name in fields}
    previous_verifier={name:getattr(original_oracle,name) for name in
                       ('SCHEMA','SESSION','MODEL','FIRST','SECOND','SOURCES','TWO_SOURCES')}
    monkeypatch.setenv('SWAAG_BROKERED_NATIVE_MODEL_URL','http://10.9.1.7:14833')
    monkeypatch.setattr(base,'_broker_private_native_root',lambda:'http://10.9.1.7:14833')
    yield
    for name,value in pristine.items():
        setattr(base,name,value)
    for name,value in previous_verifier.items():
        setattr(original_oracle,name,value)
    scenario._CONFIGURED=False


def local_original(tmp_path: Path):
    scenario.configure_original_B()
    repo=tmp_path/'source'
    repo.mkdir()
    upstream=Path(__file__).resolve().parents[1]
    for path in base.SOURCES:
        dest=repo/path
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes((upstream/path).read_bytes())
    subprocess.run(['git','init','-q',str(repo)],check=True)
    subprocess.run(['git','-C',str(repo),'config','user.email','test@example.invalid'],check=True)
    subprocess.run(['git','-C',str(repo),'config','user.name','Private original B fixture'],check=True)
    subprocess.run(['git','-C',str(repo),'add','src','scripts','tests'],check=True)
    subprocess.run(['git','-C',str(repo),'commit','-qm','Freeze different task B'],check=True)
    return repo


def test_second_original_B_user_task_frozen_different_files_and_no_prior_replay(tmp_path,monkeypatch):
    repo=local_original(tmp_path)
    folder=tmp_path/'distinct-B-original'
    m=base.prepare(repo,folder)
    assert m['schema']=='swaag-native-two-source-distinct-independent-second-original-B-v1'
    assert m['first_source']==str(repo/scenario.NEW_FIRST)
    assert m['second_source']==str(repo/scenario.NEW_SECOND)
    assert m['expected_combined_count']==sum(x['test_count'] for x in m['oracle'].values())
    assert m['source_revision']==base.git(repo,'rev-parse','HEAD')
    assert str(repo/scenario.NEW_FIRST) in (folder/'task.txt').read_text()
    assert str(repo/scenario.NEW_SECOND) in (folder/'task.txt').read_text()
    assert 'tests/test_native_broker_agent.py' not in (folder/'task.txt').read_text()
    assert base.verify_preflight(repo,folder)==m
    monkeypatch.delenv(base.OPTIN,raising=False)
    with pytest.raises(ValueError,match='opt-in'):
        base.run_once(repo,folder,'rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa')
    assert not (folder/'.original_one_use_started.json').exists()
    assert not (folder/'sessions').exists()
    with pytest.raises(FileNotFoundError):oracle.check(repo,folder)


def test_B_source_mutation_and_a_start_marker_permanently_block_same_original(tmp_path):
    repo=local_original(tmp_path);folder=tmp_path/'second-case'
    base.prepare(repo,folder)
    p=repo/scenario.NEW_SECOND
    p.write_bytes(p.read_bytes()+b'\n# externally changed source\n')
    with pytest.raises(ValueError,match='Dirty or concurrent'):
        base.verify_preflight(repo,folder)
    subprocess.run(['git','-C',str(repo),'restore','--',scenario.NEW_SECOND],check=True)
    assert base.verify_preflight(repo,folder)
    (folder/'.original_one_use_started.json').write_text('{"possible_provider_effect":true}\n')
    with pytest.raises(ValueError,match='never replay'):
        base.verify_preflight(repo,folder)


def test_distinct_B_original_real_local_HTTP_sequential_source_then_Git_verifier(tmp_path,monkeypatch):
    from swaag.native_loopback_agent import NativeBrokerAdmission
    from tests.test_native_multi_source_agent import local_two_native_tool_provider
    from swaag.native_broker_agent import _OWNER
    repo=local_original(tmp_path)
    with local_two_native_tool_provider() as (endpoint,provider):
        provider.first_path=str(repo/scenario.NEW_FIRST)
        provider.second_path=str(repo/scenario.NEW_SECOND)
        base.MODEL=provider.model_alias
        monkeypatch.setattr(base,'_broker_private_native_root',lambda:endpoint)
        monkeypatch.setattr('swaag.native_loopback_agent._native_model_root',lambda *a,**kw:endpoint)
        monkeypatch.setattr('swaag.native_multi_source_agent._native_model_root',lambda *a,**kw:endpoint)
        permit=NativeBrokerAdmission(owner=_OWNER,
            lease_id='rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
            model_alias=provider.model_alias,base_url=endpoint,
            verified_at='local_fixture_only')
        monkeypatch.setattr(base,'verify_shared_broker_admission',lambda *a,**kw:permit)
        monkeypatch.setattr('swaag.native_multi_source_agent.verify_shared_broker_admission',
            lambda *a,**kw:permit)
        folder=tmp_path/'B-fresh-only';m=base.prepare(repo,folder)
        monkeypatch.setenv(base.OPTIN,'1')
        assert base.run_once(repo,folder,permit.lease_id)==0
        assert len(provider.sent)==3
        oracle.configure_verifier_B()
        oracle.checker.MODEL=provider.model_alias
        verdict=oracle.check(repo,folder)
        assert verdict['status']=='verified_first_pass',[k for k,v in verdict['checks'].items() if not v]
        assert verdict['passed']==verdict['total']==14
        assert verdict['source_revision']==m['source_revision']
        assert verdict['model_request_count']==3 and verdict['actual_registered_tool_calls']==2
        assert verdict['model_input_roles']==[['system','user'],
            ['system','user','assistant','tool'],
            ['system','user','assistant','tool','assistant','tool']]
        with pytest.raises(ValueError,match='never replay'):
            base.verify_preflight(repo,folder)
        assert len(provider.sent)==3
