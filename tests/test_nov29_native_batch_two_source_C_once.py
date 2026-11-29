"""Fixed original C source and independent fake-provider native batch oracle."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from scripts.demos import nov29_native_batch_two_source_C_once as challenge
from scripts.demos import verify_nov29_native_batch_two_source_C_once as verifier
from swaag.native_loopback_agent import NativeBrokerAdmission
from tests.test_native_batch_source_agent import local_native_batch_provider


@pytest.fixture(autouse=True)
def dummy_private_endpoint(monkeypatch):
    monkeypatch.setenv('SWAAG_BROKERED_NATIVE_MODEL_URL','http://10.9.1.7:14833')
    monkeypatch.setattr(challenge,'_broker_private_native_root',lambda:'http://10.9.1.7:14833')


def frozen_repo(tmp_path:Path)->Path:
    repo=tmp_path/'original-C-source';repo.mkdir()
    upstream=Path(__file__).resolve().parents[1]
    for name in challenge.SOURCES:
        path=repo/name;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes((upstream/name).read_bytes())
    subprocess.run(['git','init','-q',str(repo)],check=True)
    subprocess.run(['git','-C',str(repo),'config','user.name','Source-only C test'],check=True)
    subprocess.run(['git','-C',str(repo),'config','user.email','test@example.invalid'],check=True)
    subprocess.run(['git','-C',str(repo),'add','src','scripts','tests'],check=True)
    subprocess.run(['git','-C',str(repo),'commit','-qm','Frozen independent source C test'],check=True)
    return repo


def test_batch_original_C_new_task_fixed_git_oracle_and_no_model_effect_on_prepare(tmp_path,monkeypatch):
    repo=frozen_repo(tmp_path)
    folder=tmp_path/'batch-C-evidence'
    m=challenge.prepare(repo,folder)
    assert m['schema']==challenge.SCHEMA
    assert m['first_source']==str(repo/challenge.FIRST)
    assert m['second_source']==str(repo/challenge.SECOND)
    assert m['source_revision']==challenge.git(repo,'rev-parse','HEAD')
    assert m['expected_total_count']==sum(x['test_count'] for x in m['oracle'].values())
    assert m['one_provider_response_must_have_exactly_two_distinct_native_calls'] is True
    assert (folder/'task.txt').read_text()==challenge.task(repo)
    assert challenge.verify_preflight(repo,folder)==m
    monkeypatch.delenv(challenge.OPT_IN,raising=False)
    with pytest.raises(ValueError,match='opt-in'):
        challenge.run_once(repo,folder,'rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa')
    assert not (folder/'.original_one_use_started.json').exists()
    assert not (folder/'sessions').exists()
    with pytest.raises(FileNotFoundError):verifier.check(repo,folder)


def test_batch_original_C_mutated_source_and_possible_prior_effect_never_replayed(tmp_path):
    repo=frozen_repo(tmp_path);folder=tmp_path/'batch-C-mutated'
    challenge.prepare(repo,folder)
    p=repo/challenge.SECOND
    p.write_bytes(p.read_bytes()+b'\n# concurrent change\n')
    with pytest.raises(ValueError,match='dirty'):
        challenge.verify_preflight(repo,folder)
    subprocess.run(['git','-C',str(repo),'restore','--',challenge.SECOND],check=True)
    assert challenge.verify_preflight(repo,folder)
    (folder/'.original_one_use_started.json').write_text('{"possibly_sent":true}\n')
    with pytest.raises(ValueError,match='never replay'):
        challenge.verify_preflight(repo,folder)


def _model_fake_runtime(monkeypatch,base,provider):
    monkeypatch.setattr(challenge,'MODEL',provider.model_alias)
    monkeypatch.setattr(verifier,'MODEL',provider.model_alias)
    monkeypatch.setattr(challenge,'_broker_private_native_root',lambda:base)
    monkeypatch.setattr('swaag.native_loopback_agent._native_model_root',lambda *a,**kw:base)
    monkeypatch.setattr('swaag.native_batch_source_agent._native_model_root',lambda *a,**kw:base)
    permit=NativeBrokerAdmission(owner='owner-20261128-swaag-core',
        lease_id='rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
        model_alias=provider.model_alias,base_url=base,verified_at='synthetic_local_only')
    monkeypatch.setattr(challenge,'verify_shared_broker_admission',lambda *a,**kw:permit)
    monkeypatch.setattr('swaag.native_batch_source_agent.verify_shared_broker_admission',
        lambda *a,**kw:permit)
    return permit


def test_genuine_local_first_party_SSE_two_AST_tool_batch_and_separate_original_git_verifier(
    tmp_path,monkeypatch,
):
    repo=frozen_repo(tmp_path)
    with local_native_batch_provider() as (base,provider):
        provider.first=str(repo/challenge.FIRST)
        provider.second=str(repo/challenge.SECOND)
        admit=_model_fake_runtime(monkeypatch,base,provider)
        folder=tmp_path/'original-C-local-real-http'
        manifest=challenge.prepare(repo,folder)
        monkeypatch.setenv(challenge.OPT_IN,'1')
        assert challenge.run_once(repo,folder,admit.lease_id)==0
        assert len(provider.requests)==2
        verdict=verifier.check(repo,folder)
        assert verdict['status']=='verified_first_pass',[k for k,v in verdict['checks'].items() if not v]
        assert verdict['passed']==verdict['total']==14
        assert verdict['model_request_count']==2
        assert verdict['actual_registered_native_tool_calls']==2
        assert verdict['original_source_revision']==manifest['source_revision']
        assert verdict['original_request_roles']==[['system','user'],['system','user','assistant','tool','tool']]
        assert len(provider.requests)==2
        with pytest.raises(ValueError,match='never replay'):
            challenge.verify_preflight(repo,folder)


def test_batch_original_C_wrong_second_source_call_rejected_without_tool_execution(
    tmp_path,monkeypatch,
):
    repo=frozen_repo(tmp_path)
    with local_native_batch_provider() as (base,provider):
        provider.first=str(repo/challenge.FIRST)
        provider.second=str(repo/challenge.SECOND)
        provider.mode='wrong_second_path'
        admit=_model_fake_runtime(monkeypatch,base,provider)
        folder=tmp_path/'C-invalid-source'
        challenge.prepare(repo,folder)
        monkeypatch.setenv(challenge.OPT_IN,'1')
        assert challenge.run_once(repo,folder,admit.lease_id)==3
        assert len(provider.requests)==1
        receipt=json.loads((folder/'result.json').read_text())
        assert receipt['status']=='failed_or_unverified'
        assert receipt['source_event_counts']['model_request_sent']==1
        assert receipt['source_event_counts'].get('tool_called',0)==0
        assert receipt['source_event_counts']['model_call_failed']==1
        with pytest.raises(ValueError,match='never replay'):
            challenge.verify_preflight(repo,folder)
        assert len(provider.requests)==1
