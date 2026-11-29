"""Frozen distinct E source-and-provider acceptance; no resident model."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from scripts.demos import nov29_native_batch_two_source_E_once as scenario
from scripts.demos import nov29_native_batch_two_source_C_once as base
from scripts.demos import verify_nov29_native_batch_two_source_E_once as verifier
from scripts.demos import verify_nov29_native_batch_two_source_C_once as C_verifier
from swaag.native_loopback_agent import NativeBrokerAdmission
from tests.test_native_batch_source_agent import local_native_batch_provider


@pytest.fixture(autouse=True)
def no_original_C_global_leakage(monkeypatch):
    original_fields={key:getattr(base,key) for key in (
        'SCHEMA','SESSION','MODEL','FIRST','SECOND','FILES','SOURCES','OPT_IN')}
    original_oracle={key:getattr(C_verifier,key) for key in (
        'SCHEMA','SESSION','MODEL','FIRST','SECOND','FILES','SOURCES')}
    monkeypatch.setenv('SWAAG_BROKERED_NATIVE_MODEL_URL','http://10.9.1.7:14833')
    monkeypatch.setattr(base,'_broker_private_native_root',lambda:'http://10.9.1.7:14833')
    yield
    for key,value in original_fields.items():setattr(base,key,value)
    for key,value in original_oracle.items():setattr(C_verifier,key,value)
    scenario._E_READY=False


def frozen_test_repo(tmp_path:Path)->Path:
    scenario.configure_E()
    src=tmp_path/'new-E-source'
    src.mkdir()
    root=Path(__file__).resolve().parents[1]
    for name in base.SOURCES:
        dst=src/name
        dst.parent.mkdir(parents=True,exist_ok=True)
        dst.write_bytes((root/name).read_bytes())
    subprocess.run(['git','init','-q',str(src)],check=True)
    subprocess.run(['git','-C',str(src),'config','user.name','E original synthetic fixture'],check=True)
    subprocess.run(['git','-C',str(src),'config','user.email','example@example.invalid'],check=True)
    subprocess.run(['git','-C',str(src),'add','src','scripts','tests'],check=True)
    subprocess.run(['git','-C',str(src),'commit','-qm','Freeze independent new E scenario'],check=True)
    return src


def test_distinct_E_original_user_task_and_AST_oracle_without_model_POST(tmp_path,monkeypatch):
    repo=frozen_test_repo(tmp_path)
    folder=tmp_path/'new-E-private-original'
    manifest=base.prepare(repo,folder)
    assert manifest['schema']==scenario.SCHEMA
    assert manifest['first_source']==str(repo/scenario.FIRST)
    assert manifest['second_source']==str(repo/scenario.SECOND)
    assert set(manifest['oracle'])=={scenario.FIRST,scenario.SECOND}
    assert manifest['expected_total_count']==sum(x['test_count'] for x in manifest['oracle'].values())
    assert manifest['one_provider_response_must_have_exactly_two_distinct_native_calls'] is True
    assert (folder/'task.txt').read_text()==base.task(repo)
    assert 'test_native_batch_source_agent.py' not in (folder/'task.txt').read_text()
    assert base.verify_preflight(repo,folder)==manifest
    monkeypatch.delenv(base.OPT_IN,raising=False)
    with pytest.raises(ValueError,match='opt-in'):
        base.run_once(repo,folder,'rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa')
    assert not (folder/'.original_one_use_started.json').exists()
    assert not (folder/'sessions').exists()


def test_distinct_E_original_source_change_or_effect_marker_refuses_replay(tmp_path):
    repo=frozen_test_repo(tmp_path)
    folder=tmp_path/'unspent-E'
    base.prepare(repo,folder)
    path=repo/scenario.FIRST
    path.write_bytes(path.read_bytes()+b'\n# simulated other-owner dirty file\n')
    with pytest.raises(ValueError,match='dirty'):
        base.verify_preflight(repo,folder)
    subprocess.run(['git','-C',str(repo),'restore','--',scenario.FIRST],check=True)
    assert base.verify_preflight(repo,folder)
    (folder/'.original_one_use_started.json').write_text('{"uncertain_provider_effect":true}\n')
    with pytest.raises(ValueError,match='never replay'):
        base.verify_preflight(repo,folder)


def test_distinct_E_original_fake_HTTP_two_native_tool_calls_and_independent_oracle(tmp_path,monkeypatch):
    repo=frozen_test_repo(tmp_path)
    with local_native_batch_provider() as (endpoint,server):
        server.first=str(repo/scenario.FIRST)
        server.second=str(repo/scenario.SECOND)
        monkeypatch.setattr(base,'_broker_private_native_root',lambda:endpoint)
        monkeypatch.setattr('swaag.native_loopback_agent._native_model_root',lambda *a,**kw:endpoint)
        monkeypatch.setattr('swaag.native_batch_source_agent._native_model_root',lambda *a,**kw:endpoint)
        monkeypatch.setattr(base,'MODEL',server.model_alias)
        permitted=NativeBrokerAdmission(owner='owner-20261128-swaag-core',
            lease_id='rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
            model_alias=server.model_alias,base_url=endpoint,verified_at='local fixture only')
        monkeypatch.setattr(base,'verify_shared_broker_admission',lambda *a,**kw:permitted)
        monkeypatch.setattr('swaag.native_batch_source_agent.verify_shared_broker_admission',lambda *a,**kw:permitted)
        folder=tmp_path/'new-E-verified-local'
        original=base.prepare(repo,folder)
        monkeypatch.setenv(base.OPT_IN,'1')
        assert base.run_once(repo,folder,permitted.lease_id)==0
        assert len(server.requests)==2
        verifier.configure_verifier_E()
        C_verifier.MODEL=server.model_alias
        verdict=verifier.check(repo,folder)
        assert verdict['status']=='verified_first_pass',[k for k,v in verdict['checks'].items() if not v]
        assert verdict['passed']==verdict['total']==14
        assert verdict['model_request_count']==2 and verdict['actual_registered_native_tool_calls']==2
        assert verdict['original_source_revision']==original['source_revision']
        assert verdict['original_request_roles']==[['system','user'],['system','user','assistant','tool','tool']]
        with pytest.raises(ValueError,match='never replay'):
            base.verify_preflight(repo,folder)
        assert len(server.requests)==2


def test_distinct_E_wrong_second_source_fails_before_tool_and_proves_no_replay(tmp_path,monkeypatch):
    repo=frozen_test_repo(tmp_path)
    with local_native_batch_provider() as (endpoint,server):
        server.first=str(repo/scenario.FIRST);server.second=str(repo/scenario.SECOND)
        server.mode='wrong_second_path'
        monkeypatch.setattr(base,'_broker_private_native_root',lambda:endpoint)
        monkeypatch.setattr('swaag.native_loopback_agent._native_model_root',lambda *a,**kw:endpoint)
        monkeypatch.setattr('swaag.native_batch_source_agent._native_model_root',lambda *a,**kw:endpoint)
        monkeypatch.setattr(base,'MODEL',server.model_alias)
        permitted=NativeBrokerAdmission(owner='owner-20261128-swaag-core',
            lease_id='rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
            model_alias=server.model_alias,base_url=endpoint,verified_at='local fixture only')
        monkeypatch.setattr(base,'verify_shared_broker_admission',lambda *a,**kw:permitted)
        monkeypatch.setattr('swaag.native_batch_source_agent.verify_shared_broker_admission',lambda *a,**kw:permitted)
        folder=tmp_path/'new-E-negative'
        base.prepare(repo,folder)
        monkeypatch.setenv(base.OPT_IN,'1')
        assert base.run_once(repo,folder,permitted.lease_id)==3
        assert len(server.requests)==1
        result=json.loads((folder/'result.json').read_text())
        assert result['status']=='failed_or_unverified'
        assert result['source_event_counts']['model_request_sent']==1
        assert result['source_event_counts'].get('tool_called',0)==0
        assert result['source_event_counts']['model_call_failed']==1
        with pytest.raises(ValueError,match='never replay'):
            base.verify_preflight(repo,folder)
        assert len(server.requests)==1
