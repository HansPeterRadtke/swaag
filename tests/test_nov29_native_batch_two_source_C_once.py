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


def test_independent_C_verifier_rejects_false_filesystem_text_even_when_history_chain_rehashed(
    tmp_path,monkeypatch,
):
    """Source-verifier must not trust reported tool source_hash alone.

    Rebuild a deliberately tampered *local fixture* hash chain with matching
    dependent event references, while leaving original Git blobs and tool
    result assertions untouched. Independent read events must reject the lie.
    This never modifies any real owner Qwen original or sends a model request.
    """
    from copy import deepcopy
    from swaag.events import compute_event_hash,verify_event_integrity
    from swaag.types import HistoryEvent
    repo=frozen_repo(tmp_path)
    with local_native_batch_provider() as (base,provider):
        provider.first=str(repo/challenge.FIRST)
        provider.second=str(repo/challenge.SECOND)
        permit=_model_fake_runtime(monkeypatch,base,provider)
        folder=tmp_path/'fake-tamper-evidence';challenge.prepare(repo,folder)
        monkeypatch.setenv(challenge.OPT_IN,'1')
        assert challenge.run_once(repo,folder,permit.lease_id)==0
        clean=verifier.check(repo,folder)
        assert clean['status']=='verified_first_pass'
        journal=next((folder/'sessions').glob('*/complete_history.jsonl'))
        events=[HistoryEvent(**json.loads(line)) for line in journal.read_text().splitlines() if line.strip()]
        changed=deepcopy(events)
        victim=next(e for e in changed if e.event_type=='filesystem_read')
        assert 'def test_' in victim.payload['text']
        victim.payload['text']='# Deliberately different source read.\n'+victim.payload['text']
        victim.payload['size_chars']=len(victim.payload['text'])
        sha_mapping={}
        previous=None
        def replace_original_hash_refs(obj):
            if isinstance(obj,str):return sha_mapping.get(obj,obj)
            if isinstance(obj,list):return [replace_original_hash_refs(v) for v in obj]
            if isinstance(obj,dict):
                return {k:replace_original_hash_refs(v) for k,v in obj.items()}
            return obj
        for e in changed:
            old=e.hash
            e.prev_hash=previous
            e.payload=replace_original_hash_refs(e.payload)
            e.metadata=replace_original_hash_refs(e.metadata)
            e.hash=compute_event_hash(e)
            sha_mapping[old]=e.hash
            verify_event_integrity(e,previous)
            previous=e.hash
        journal.write_text(''.join(json.dumps(e.__dict__ if hasattr(e,'__dict__') else {
            'id':e.id,'sequence':e.sequence,'session_id':e.session_id,
            'timestamp':e.timestamp,'type':e.type,'version':e.version,
            'payload':e.payload,'metadata':e.metadata,'prev_hash':e.prev_hash,
            'hash':e.hash},sort_keys=True)+'\n' for e in changed))
        result_path=folder/'result.json'
        result=json.loads(result_path.read_text())
        result['source_last_event_hash']=changed[-1].hash
        result_path.write_text(json.dumps(result)+'\n')
        negative=verifier.check(repo,folder)
        assert negative['status']=='failed_or_unverified'
        assert negative['checks']['original_event_chain_hashes_and_single_source_session_verified']
        assert negative['checks']['first_registered_real_AST_file_result_matches_original_Git']
        assert negative['checks']['second_registered_real_AST_file_result_matches_original_Git']
        assert negative['checks']['two_real_permissioned_file_read_source_event_pairs_no_unauthorized_tool'] is False
        assert len(provider.requests)==2
