"""A real local HTTP native function, clean pre-final cancel, and no-replay resume."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from scripts.demos import nov29_broker_native_cancel_resume_oneuse as challenge
from scripts.demos import verify_nov29_broker_native_cancel_resume_oneuse as oracle
from scripts.demos import nov29_native_broker_original_oneuse as prior
from swaag.native_loopback_agent import NativeBrokerAdmission
from tests.test_native_loopback_agent import local_native_provider


@pytest.fixture(autouse=True)
def dummy_private_broker(monkeypatch):
    """All local source tests use a synthetic non-owner private IP only."""
    monkeypatch.setenv('SWAAG_BROKERED_NATIVE_MODEL_URL','http://10.9.1.7:14833')
    monkeypatch.setattr(challenge,'URL','http://10.9.1.7:14833/v1')
    monkeypatch.setattr(oracle,'URL','http://10.9.1.7:14833/v1')
    monkeypatch.setattr(prior,'URL','http://10.9.1.7:14833/v1')


def synthetic_source(tmp_path: Path) -> Path:
    root=tmp_path/'frozen-source';root.mkdir()
    upstream=Path(__file__).resolve().parents[1]
    for name in challenge.SOURCES:
        path=root/name;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes((upstream/name).read_bytes())
    subprocess.run(['git','init','-q',str(root)],check=True)
    subprocess.run(['git','-C',str(root),'config','user.name','Isolated Native Cancellation Test'],check=True)
    subprocess.run(['git','-C',str(root),'config','user.email','test@example.invalid'],check=True)
    subprocess.run(['git','-C',str(root),'add','src','scripts'],check=True)
    subprocess.run(['git','-C',str(root),'commit','-qm','Frozen synthetic cancellation source'],check=True)
    return root


def set_fake_server(monkeypatch,base,server):
    server.expression='(9 * 7) - 2'
    monkeypatch.setattr(challenge,'MODEL',server.model_alias)
    monkeypatch.setattr(oracle,'MODEL',server.model_alias)
    monkeypatch.setattr(prior,'MODEL',server.model_alias)
    monkeypatch.setattr(challenge,'URL',base+'/v1')
    monkeypatch.setattr(oracle,'URL',base+'/v1')
    monkeypatch.setattr(prior,'URL',base+'/v1')
    monkeypatch.setattr(challenge,'_broker_private_native_root',lambda:base)
    monkeypatch.setattr('swaag.native_loopback_agent._native_model_root',lambda *args,**kwargs:base)
    from swaag.native_broker_agent import _OWNER
    permit=lambda lease:NativeBrokerAdmission(owner=_OWNER,
        lease_id=lease,model_alias=server.model_alias,base_url=base,
        verified_at='only_test_local_http')
    monkeypatch.setattr(challenge,'verify_shared_broker_admission',
        lambda runtime,*,lease_id,cancel_check,require_idle=True:permit(lease_id))
    monkeypatch.setattr('swaag.native_broker_agent.verify_shared_broker_admission',
        lambda runtime,*,lease_id,cancel_check,require_idle=True:permit(lease_id))
    monkeypatch.setattr(challenge,'_original_first_process_still_live',lambda pid:False)


def test_original_freeze_requires_new_clean_source_and_no_implicit_model_effect(tmp_path,monkeypatch):
    repo=synthetic_source(tmp_path)
    folder=tmp_path/'original'
    manifest=challenge.prepare(repo,folder)
    assert manifest['model_url']==challenge.URL
    assert manifest['expected_result']==61 and manifest['expression']=='9*7-2'
    assert manifest['two_separately_broker_admitted_processes'] is True
    assert len(manifest['source_sha256'])==len(challenge.SOURCES)
    assert not (folder/'first-started.json').exists()
    assert challenge.verify_prepared(repo,folder,stage='first')==manifest
    monkeypatch.delenv(challenge.FIRST_OPTIN,raising=False)
    with pytest.raises(ValueError,match='not opted in'):
        challenge.run_first(repo,folder,'rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa')
    assert not (folder/'first-started.json').exists()
    with pytest.raises(FileNotFoundError):oracle.check(repo,folder)


def test_source_mutation_and_original_model_marker_fail_without_replaying(tmp_path):
    repo=synthetic_source(tmp_path);folder=tmp_path/'first-original'
    challenge.prepare(repo,folder)
    target=repo/challenge.SOURCES[0]
    target.write_bytes(target.read_bytes()+b'\n# Concurrent change must not be used for same original.\n')
    with pytest.raises(ValueError,match='dirty source'):
        challenge.verify_prepared(repo,folder,stage='first')
    subprocess.run(['git','-C',str(repo),'restore','--',challenge.SOURCES[0]],check=True)
    assert challenge.verify_prepared(repo,folder,stage='first')
    (folder/'first-started.json').write_text('{"model_effect":"possibly_sent"}\n')
    with pytest.raises(ValueError,match='never replay first stage'):
        challenge.verify_prepared(repo,folder,stage='first')


def test_full_two_process_source_recovered_native_tool_with_distinct_lease_and_independent_verifier(
    tmp_path,monkeypatch,
):
    repo=synthetic_source(tmp_path)
    with local_native_provider() as (base,server):
        set_fake_server(monkeypatch,base,server)
        folder=tmp_path/'fresh-native-cancel'
        challenge.prepare(repo,folder)
        first='rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'
        second='rb_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb'
        monkeypatch.setenv(challenge.FIRST_OPTIN,'1')
        assert challenge.run_first(repo,folder,first)==0
        assert server.http_completions==1
        prior_marker=json.loads((folder/'first-result.json').read_text())
        assert prior_marker['status']=='cancelled_after_verified_tool_result_pre_final'
        assert prior_marker['source_event_counts']['model_request_sent']==1
        assert prior_marker['source_event_counts']['tool_result']==1
        assert not (folder/'resume-started.json').exists()
        with pytest.raises(ValueError,match='separately renewed model lease'):
            monkeypatch.setenv(challenge.RESUME_OPTIN,'1')
            challenge.run_resume(repo,folder,first)
        assert server.http_completions==1
        # Simulate the second OS worker identity without launching a model
        # subprocess from this local controlled HTTP fixture.
        original_pid=json.loads((folder/'first-started.json').read_text())['pid']
        monkeypatch.setattr(challenge,'_current_process_pid',lambda:original_pid+100_000)
        assert challenge.run_resume(repo,folder,second)==0
        assert server.http_completions==2
        final=json.loads((folder/'resume-result.json').read_text())
        assert final['source_event_counts']['model_request_sent']==2
        assert final['source_event_counts']['tool_called']==1
        assert final['source_event_counts']['tool_result']==1
        verdict=oracle.check(repo,folder)
        assert verdict['status']=='verified_first_pass',[k for k,v in verdict['checks'].items() if not v]
        assert verdict['passed']==verdict['total']==14
        assert verdict['original_input_roles']==[['system','user'],['system','user','assistant','tool']]
        assert verdict['model_request_count']==2 and verdict['actual_tool_calls']==1
        assert server.http_completions==2
        with pytest.raises(ValueError,match='never replay'):
            challenge.verify_prepared(repo,folder,stage='resume')


def test_uncertain_already_sent_final_is_never_retried_and_original_tool_not_reexecuted(
    tmp_path,monkeypatch,
):
    repo=synthetic_source(tmp_path)
    with local_native_provider() as (base,server):
        set_fake_server(monkeypatch,base,server)
        folder=tmp_path/'uncertain_final';challenge.prepare(repo,folder)
        monkeypatch.setenv(challenge.FIRST_OPTIN,'1')
        monkeypatch.setenv(challenge.RESUME_OPTIN,'1')
        first='rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'
        second='rb_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb'
        assert challenge.run_first(repo,folder,first)==0
        server.mode='final_no_done'
        assert challenge.run_resume(repo,folder,second)==3
        assert server.http_completions==2
        report=json.loads((folder/'resume-result.json').read_text())
        assert report['status']=='failed_or_unverified'
        assert report['source_event_counts']['model_call_failed']==1
        assert report['source_event_counts']['model_request_sent']==2
        assert report['source_event_counts']['tool_result']==1
        with pytest.raises(ValueError,match='never replay'):
            challenge.run_resume(repo,folder,'rb_cccccccccccccccccccccccccccccccc')
        assert server.http_completions==2


def test_corrupted_original_first_result_cannot_be_resumed_even_with_an_active_new_lease(
    tmp_path,monkeypatch,
):
    repo=synthetic_source(tmp_path)
    with local_native_provider() as (base,server):
        set_fake_server(monkeypatch,base,server)
        folder=tmp_path/'original_then_tamper';challenge.prepare(repo,folder)
        monkeypatch.setenv(challenge.FIRST_OPTIN,'1')
        monkeypatch.setenv(challenge.RESUME_OPTIN,'1')
        original_lease='rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'
        new_lease='rb_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb'
        assert challenge.run_first(repo,folder,original_lease)==0
        assert server.http_completions==1
        result_file=folder/'first-result.json'
        original=json.loads(result_file.read_text())
        original['last_event_hash']='0'*64
        result_file.write_text(json.dumps(original)+'\n')
        with pytest.raises(ValueError,match='source result changed'):
            challenge.run_resume(repo,folder,new_lease)
        assert not (folder/'resume-started.json').exists()
        assert server.http_completions==1


def test_first_process_must_be_proven_exited_before_second_process_can_admit_provider(
    tmp_path,monkeypatch,
):
    repo=synthetic_source(tmp_path)
    with local_native_provider() as (base,server):
        set_fake_server(monkeypatch,base,server)
        folder=tmp_path/'original_still_live';challenge.prepare(repo,folder)
        monkeypatch.setenv(challenge.FIRST_OPTIN,'1')
        monkeypatch.setenv(challenge.RESUME_OPTIN,'1')
        assert challenge.run_first(repo,folder,'rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa')==0
        monkeypatch.setattr(challenge,'_original_first_process_still_live',lambda pid:True)
        with pytest.raises(ValueError,match='still exists'):
            challenge.run_resume(repo,folder,'rb_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb')
        assert not (folder/'resume-started.json').exists()
        assert server.http_completions==1


def test_read_only_cli_native_resume_status_detects_exact_eligible_first_phase_and_blocks_after_final(
    tmp_path,monkeypatch,
):
    import hashlib
    import sys
    from swaag.config import load_config
    from swaag.runtime import AgentRuntime
    from swaag.native_recovery_status import inspect_native_final_resume_source
    repo=synthetic_source(tmp_path)
    with local_native_provider() as (base,server):
        set_fake_server(monkeypatch,base,server)
        folder=tmp_path/'original_with_cli_status'
        challenge.prepare(repo,folder)
        first='rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'
        second='rb_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb'
        monkeypatch.setenv(challenge.FIRST_OPTIN,'1')
        monkeypatch.setenv(challenge.RESUME_OPTIN,'1')
        assert challenge.run_first(repo,folder,first)==0
        journal=next((folder/'sessions').glob('*/complete_history.jsonl'))
        initial_hash=hashlib.sha256(journal.read_bytes()).hexdigest()
        runtime=AgentRuntime(load_config([str(folder/'config.toml')]))
        status=inspect_native_final_resume_source(runtime,challenge.SESSION)
        assert status['source_eligible'] is True
        assert status['model_request_count']==1
        assert status['tool_result_count']==1
        assert status['status']=='source_eligible_requires_fresh_admission'
        assert status['performs_model_requests'] is False
        assert status['executes_tools'] is False
        proc=subprocess.run([sys.executable,'-m','swaag','--config',str(folder/'config.toml'),
                              'history','native-resume-status',challenge.SESSION],
                            capture_output=True,text=True,timeout=15)
        assert proc.returncode==0,proc.stderr
        cli=json.loads(proc.stdout)
        assert cli['source_eligible'] is True
        assert cli['last_source_event_hash']==status['last_source_event_hash']
        assert hashlib.sha256(journal.read_bytes()).hexdigest()==initial_hash
        assert server.http_completions==1
        pid=json.loads((folder/'first-started.json').read_text())['pid']
        monkeypatch.setattr(challenge,'_current_process_pid',lambda:pid+42_000)
        assert challenge.run_resume(repo,folder,second)==0
        assert server.http_completions==2
        completed=inspect_native_final_resume_source(
            AgentRuntime(load_config([str(folder/'config.toml')])),challenge.SESSION)
        assert completed['source_eligible'] is False
        assert completed['model_request_count']==2
        proc=subprocess.run([sys.executable,'-m','swaag','--config',str(folder/'config.toml'),
                              'history','native-resume-status',challenge.SESSION],
                            capture_output=True,text=True,timeout=15)
        assert proc.returncode==3
        assert json.loads(proc.stdout)['source_eligible'] is False
        assert server.http_completions==2


def test_native_resume_status_never_treats_uncertain_already_sent_final_as_eligible(tmp_path,monkeypatch):
    from swaag.config import load_config
    from swaag.runtime import AgentRuntime
    from swaag.native_recovery_status import inspect_native_final_resume_source
    repo=synthetic_source(tmp_path)
    with local_native_provider() as (base,server):
        set_fake_server(monkeypatch,base,server)
        folder=tmp_path/'uncertain_native_final_status';challenge.prepare(repo,folder)
        monkeypatch.setenv(challenge.FIRST_OPTIN,'1')
        monkeypatch.setenv(challenge.RESUME_OPTIN,'1')
        assert challenge.run_first(repo,folder,'rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa')==0
        server.mode='final_no_done'
        assert challenge.run_resume(repo,folder,'rb_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb')==3
        report=inspect_native_final_resume_source(
            AgentRuntime(load_config([str(folder/'config.toml')])),challenge.SESSION)
        assert not report['source_eligible']
        assert report['model_request_count']==2
        assert report['status']=='not_eligible'
        assert server.http_completions==2


def test_native_resume_inspector_fails_closed_after_tool_authority_revoked(
    tmp_path,monkeypatch,
):
    from swaag.config import load_config
    from swaag.runtime import AgentRuntime
    from swaag.native_recovery_status import inspect_native_final_resume_source
    repo=synthetic_source(tmp_path)
    with local_native_provider() as (base,server):
        set_fake_server(monkeypatch,base,server)
        folder=tmp_path/'original_now_revoked';challenge.prepare(repo,folder)
        monkeypatch.setenv(challenge.FIRST_OPTIN,'1')
        assert challenge.run_first(repo,folder,'rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa')==0
        assert server.http_completions==1
        cfg=load_config([str(folder/'config.toml')]);cfg.tools.enabled=[]
        report=inspect_native_final_resume_source(AgentRuntime(cfg),challenge.SESSION)
        assert report['source_eligible'] is False
        assert 'authority' in report['reason']
        assert report['model_request_count']==1
        assert report['tool_result_count']==1
        assert server.http_completions==1


def test_native_resume_inspector_reports_missing_source_without_starting_model(tmp_path):
    from swaag.config import load_config
    from swaag.runtime import AgentRuntime
    from swaag.native_recovery_status import inspect_native_final_resume_source
    repo=synthetic_source(tmp_path)
    folder=tmp_path/'empty_original';challenge.prepare(repo,folder)
    runtime=AgentRuntime(load_config([str(folder/'config.toml')]))
    report=inspect_native_final_resume_source(runtime,challenge.SESSION)
    assert report['source_eligible'] is False
    assert report['model_request_count']==0
    assert report['tool_result_count']==0
    assert report['performs_model_requests'] is False
    assert report['executes_tools'] is False
    assert not (folder/'first-started.json').exists()
