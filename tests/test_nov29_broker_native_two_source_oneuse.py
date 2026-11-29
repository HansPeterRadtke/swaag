"""Freeze and independently accept/reject original two-native-tool HTTP tasks."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from scripts.demos import nov29_broker_native_two_source_oneuse as challenge
from scripts.demos import verify_nov29_broker_native_two_source_oneuse as verifier
from swaag.native_loopback_agent import NativeBrokerAdmission
from tests.test_native_multi_source_agent import local_two_native_tool_provider


@pytest.fixture(autouse=True)
def local_only_target(monkeypatch):
    # Fixture-only address is never the user's production overlay endpoint.
    monkeypatch.setenv('SWAAG_BROKERED_NATIVE_MODEL_URL','http://10.9.1.7:14833')
    monkeypatch.setattr(challenge,'MODEL','test_loopback_model_origin_source')
    monkeypatch.setattr(verifier,'MODEL','test_loopback_model_origin_source')
    monkeypatch.setattr(challenge,'_broker_private_native_root',lambda:'http://10.9.1.7:14833')


def original_source_tree(tmp_path: Path) -> Path:
    repo=tmp_path/'frozen-source';repo.mkdir()
    upstream=Path(__file__).resolve().parents[1]
    for file in challenge.SOURCES:
        dest=repo/file;dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes((upstream/file).read_bytes())
    subprocess.run(['git','init','-q',str(repo)],check=True)
    subprocess.run(['git','-C',str(repo),'config','user.name','Original Fixture'],check=True)
    subprocess.run(['git','-C',str(repo),'config','user.email','fixture@example.invalid'],check=True)
    subprocess.run(['git','-C',str(repo),'add','src','scripts','tests'],check=True)
    subprocess.run(['git','-C',str(repo),'commit','-qm','Synthetic only source original'],check=True)
    return repo


def test_prepare_frozen_separate_two_file_original_never_posts_any_model(tmp_path,monkeypatch):
    repo=original_source_tree(tmp_path)
    folder=tmp_path/'original-evidence'
    m=challenge.prepare(repo,folder)
    assert m['schema']==challenge.SCHEMA
    assert m['native_tool']=='python_source_structure'
    assert m['model']=='test_loopback_model_origin_source'
    assert set(m['oracle'])==set(challenge.TWO_SOURCES)
    assert m['expected_combined_count']==sum(x['test_count'] for x in m['oracle'].values())
    assert m['first_source']==str(repo/challenge.FIRST)
    assert m['second_source']==str(repo/challenge.SECOND)
    assert (folder/'task.txt').read_text()==challenge.original_user_request(repo)
    assert 'allow_side_effect_tools = false' in (folder/'config.toml').read_text()
    assert not (folder/'.original_one_use_started.json').exists()
    assert challenge.verify_preflight(repo,folder)==m
    monkeypatch.delenv(challenge.OPTIN,raising=False)
    with pytest.raises(ValueError,match='opt-in'):
        challenge.run_once(repo,folder,'rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa')
    assert not (folder/'.original_one_use_started.json').exists()
    with pytest.raises(FileNotFoundError):verifier.check(repo,folder)


def test_source_changes_or_preexisting_original_send_marker_block_fresh_attempt(tmp_path):
    repo=original_source_tree(tmp_path)
    folder=tmp_path/'unchanged-only';challenge.prepare(repo,folder)
    path=repo/challenge.FIRST
    path.write_text(path.read_text()+'\n# other worker dirty file\n')
    with pytest.raises(ValueError,match='Dirty or concurrent'):
        challenge.verify_preflight(repo,folder)
    subprocess.run(['git','-C',str(repo),'restore','--',challenge.FIRST],check=True)
    assert challenge.verify_preflight(repo,folder)
    (folder/'.original_one_use_started.json').write_text('{"possible_original_provider_post":true}\n')
    with pytest.raises(ValueError,match='never replay'):
        challenge.verify_preflight(repo,folder)


def test_authentic_local_sse_two_registered_source_tools_independent_git_ast_acceptance(tmp_path,monkeypatch):
    repo=original_source_tree(tmp_path)
    with local_two_native_tool_provider() as (base,server):
        server.first_path=str(repo/challenge.FIRST)
        server.second_path=str(repo/challenge.SECOND)
        monkeypatch.setattr(challenge,'_broker_private_native_root',lambda:base)
        monkeypatch.setattr('swaag.native_loopback_agent._native_model_root',lambda *a,**k:base)
        monkeypatch.setattr('swaag.native_multi_source_agent._native_model_root',lambda *a,**k:base)
        from swaag.native_broker_agent import _OWNER
        permit=NativeBrokerAdmission(owner=_OWNER,
            lease_id='rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
            model_alias=server.model_alias,base_url=base,verified_at='local_fixture_only')
        monkeypatch.setattr(challenge,'verify_shared_broker_admission',lambda *a,**k:permit)
        monkeypatch.setattr('swaag.native_multi_source_agent.verify_shared_broker_admission',
                            lambda *a,**k:permit)
        folder=tmp_path/'fresh-original'
        manifest=challenge.prepare(repo,folder)
        monkeypatch.setenv(challenge.OPTIN,'1')
        assert challenge.run_once(repo,folder,permit.lease_id)==0
        assert len(server.sent)==3
        outcome=verifier.check(repo,folder)
        assert outcome['status']=='verified_first_pass',[k for k,v in outcome['checks'].items() if not v]
        assert outcome['passed']==outcome['total']==14
        assert outcome['model_request_count']==3 and outcome['actual_registered_tool_calls']==2
        assert outcome['model_input_roles']==[['system','user'],
            ['system','user','assistant','tool'],
            ['system','user','assistant','tool','assistant','tool']]
        assert len(server.sent)==3
        with pytest.raises(ValueError,match='never replay'):
            challenge.verify_preflight(repo,folder)


def test_wrong_second_native_source_path_cannot_be_reclassified_as_accepted_result(tmp_path,monkeypatch):
    repo=original_source_tree(tmp_path)
    with local_two_native_tool_provider() as (base,server):
        server.first_path=str(repo/challenge.FIRST)
        server.second_path=str(repo/challenge.SECOND)
        server.mode='wrong_second_path'
        monkeypatch.setattr(challenge,'_broker_private_native_root',lambda:base)
        monkeypatch.setattr('swaag.native_loopback_agent._native_model_root',lambda *a,**k:base)
        monkeypatch.setattr('swaag.native_multi_source_agent._native_model_root',lambda *a,**k:base)
        permit=NativeBrokerAdmission(owner='owner-20261128-swaag-core',
            lease_id='rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
            model_alias=server.model_alias,base_url=base,verified_at='fixture_only')
        monkeypatch.setattr(challenge,'verify_shared_broker_admission',lambda *a,**k:permit)
        monkeypatch.setattr('swaag.native_multi_source_agent.verify_shared_broker_admission',lambda *a,**k:permit)
        folder=tmp_path/'negative-original';challenge.prepare(repo,folder)
        monkeypatch.setenv(challenge.OPTIN,'1')
        assert challenge.run_once(repo,folder,permit.lease_id)==3
        assert len(server.sent)==2
        result=json.loads((folder/'result.json').read_text())
        assert result['status']=='failed_or_unverified'
        assert result['history_event_counts']['tool_result']==1
        assert result['history_event_counts']['model_call_failed']==1
        assert result['history_event_counts'].get('turn_finished',0)==0
        assert len(server.sent)==2


def test_complete_native_tool_transcript_with_unsupported_final_is_rejected_by_independent_ast_oracle(
    tmp_path,monkeypatch,
):
    repo=original_source_tree(tmp_path)
    with local_two_native_tool_provider() as (base,server):
        server.first_path=str(repo/challenge.FIRST)
        server.second_path=str(repo/challenge.SECOND)
        server.mode='unsupported_final_content'
        monkeypatch.setattr(challenge,'_broker_private_native_root',lambda:base)
        monkeypatch.setattr('swaag.native_loopback_agent._native_model_root',lambda *a,**k:base)
        monkeypatch.setattr('swaag.native_multi_source_agent._native_model_root',lambda *a,**k:base)
        permit=NativeBrokerAdmission(owner='owner-20261128-swaag-core',
            lease_id='rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
            model_alias=server.model_alias,base_url=base,verified_at='fixture_only')
        monkeypatch.setattr(challenge,'verify_shared_broker_admission',lambda *a,**k:permit)
        monkeypatch.setattr('swaag.native_multi_source_agent.verify_shared_broker_admission',lambda *a,**k:permit)
        folder=tmp_path/'insufficient_content_original';challenge.prepare(repo,folder)
        monkeypatch.setenv(challenge.OPTIN,'1')
        assert challenge.run_once(repo,folder,permit.lease_id)==3
        assert len(server.sent)==3
        receipt=json.loads((folder/'result.json').read_text())
        assert receipt['status']=='failed_or_unverified'
        assert receipt['history_event_counts']['completion_evaluated']==1
        assert receipt['history_event_counts'].get('turn_finished',0)==0
        source=next((folder/'sessions').glob('*/complete_history.jsonl'))
        rows=[json.loads(x) for x in source.read_text().splitlines() if x.strip()]
        evaluated=[x for x in rows if x['type']=='completion_evaluated']
        assert len(evaluated)==1 and evaluated[0]['payload']['complete'] is False
        assert evaluated[0]['payload']['no_automatic_model_retry'] is True
        verdict=verifier.check(repo,folder)
        assert verdict['status']=='failed_or_unverified'
        assert verdict['model_request_count']==3 and verdict['actual_registered_tool_calls']==2
        assert verdict['checks']['first_original_git_source_ast_and_actual_read_result'] is True
        assert verdict['checks']['second_distinct_original_git_source_ast_and_actual_read_result'] is True
        assert verdict['checks']['real_final_native_model_answer_complete_and_matches_both_sources'] is False
        assert len(server.sent)==3
