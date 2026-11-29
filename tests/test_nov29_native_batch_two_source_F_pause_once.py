"""Actual two separate Python OS processes and real local HTTP native SSE.

The first exits after TWO registered source reads, BEFORE any final provider
POST. The second reopens the original session under a DISTINCT broker lease,
executes final ONLY, and an independent read-only Git oracle accepts it.
No resident Qwen, external credentials, live models, or shared files touched.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
import textwrap

import pytest

from scripts.demos import nov29_native_batch_two_source_F_pause_once as scenario
from scripts.demos import nov29_native_batch_two_source_C_once as base
from scripts.demos import verify_nov29_native_batch_two_source_F_pause_once as verifier
from scripts.demos import verify_nov29_native_batch_two_source_C_once as oracle
from tests.test_native_batch_source_agent import local_native_batch_provider

FIRST_LEASE='rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'
FINAL_LEASE='rb_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb'


@pytest.fixture(autouse=True)
def preserve_existing_C_constants(monkeypatch):
    old={key:getattr(base,key) for key in (
        'SCHEMA','SESSION','MODEL','FIRST','SECOND','FILES','SOURCES','OPT_IN')}
    old_verifier={key:getattr(oracle,key) for key in
        ('SCHEMA','SESSION','MODEL','FIRST','SECOND','FILES','SOURCES')}
    yield
    for key,value in old.items():setattr(base,key,value)
    for key,value in old_verifier.items():setattr(oracle,key,value)
    scenario._READY=False


def make_original_repo(tmp_path:Path)->Path:
    scenario.configure_F()
    src=tmp_path/'separately_frozen_original_F'
    src.mkdir()
    root=Path(__file__).resolve().parents[1]
    # A genuinely separate OS process must import SWAAG from the exact
    # frozen test Git checkout, not silently fall back to an installed source
    # tree. Copy only the package (no compiled caches) plus the fixed scripts
    # and oracle files. The temporary fixture is never an external artifact.
    shutil.copytree(root/'src/swaag',src/'src/swaag',
                    ignore=shutil.ignore_patterns('__pycache__','*.pyc','.pytest_cache'))
    for relative in base.SOURCES:
        d=src/relative
        d.parent.mkdir(parents=True,exist_ok=True)
        d.write_bytes((root/relative).read_bytes())
    subprocess.run(['git','init','-q',str(src)],check=True)
    subprocess.run(['git','-C',str(src),'config','user.name','Private original F fixture'],check=True)
    subprocess.run(['git','-C',str(src),'config','user.email','example@example.invalid'],check=True)
    subprocess.run(['git','-C',str(src),'add','src','scripts','tests'],check=True)
    subprocess.run(['git','-C',str(src),'commit','-qm','Independently frozen F source'],check=True)
    assert not subprocess.check_output(['git','-C',str(src),'status','--porcelain'],text=True).strip()
    return src


def run_separate_process(repo:Path,folder:Path,endpoint:str,model:str,
                         stage:str,lease_id:str='',*,mode:str='good') -> subprocess.CompletedProcess:
    code=textwrap.dedent('''
      import os,sys
      from scripts.demos import nov29_native_batch_two_source_F_pause_once as f
      from scripts.demos import nov29_native_batch_two_source_C_once as c
      from scripts.demos import verify_nov29_native_batch_two_source_C_once as v
      import swaag.native_batch_source_agent as batch
      import swaag.native_loopback_agent as loopback
      from swaag.native_loopback_agent import NativeBrokerAdmission
      f.configure_F()
      base=sys.argv[1];model=sys.argv[2]
      c.MODEL=model;f.MODEL=model;v.MODEL=model
      c._broker_private_native_root=lambda:base
      f._broker_private_native_root=lambda:base
      loopback._native_model_root=lambda *a,**kw:base
      batch._native_model_root=lambda *a,**kw:base
      def admission(*args,**kwargs):
          return NativeBrokerAdmission(
              owner='owner-20261128-swaag-core',lease_id=kwargs['lease_id'],
              model_alias=model,base_url=base,verified_at='first_party_loopback_fixture_only')
      f.verify_shared_broker_admission=admission
      batch.verify_shared_broker_admission=admission
      sys.argv=['F original', '--repo',sys.argv[3], '--evidence',sys.argv[4],
                sys.argv[5],'--lease-id',sys.argv[6]]
      raise SystemExit(f.main())
    ''')
    env=dict(os.environ)
    env['PYTHONPATH']=str(repo/'src')+os.pathsep+str(repo)+os.pathsep+env.get('PYTHONPATH','')
    env['SWAAG_BROKERED_NATIVE_MODEL_URL']=endpoint
    env.pop(scenario.FIRST_OPT_IN,None)
    env.pop(scenario.FINAL_OPT_IN,None)
    if stage=='--run-first':env[scenario.FIRST_OPT_IN]='1'
    if stage=='--resume-final':env[scenario.FINAL_OPT_IN]='1'
    return subprocess.run([sys.executable,'-c',code,endpoint,model,str(repo),str(folder),stage,lease_id],
                          text=True,capture_output=True,cwd=repo,env=env,timeout=35)


def stages(repo,folder,endpoint,server):
    first=run_separate_process(repo,folder,endpoint,server.model_alias,'--prepare')
    assert first.returncode==0,first.stdout+'\n'+first.stderr
    stage=run_separate_process(repo,folder,endpoint,server.model_alias,'--run-first',FIRST_LEASE)
    assert stage.returncode==0,stage.stdout+'\n'+stage.stderr
    assert len(server.requests)==1
    initial=json.loads((folder/'initial-stage-result.json').read_text())
    assert initial['status']=='two_real_source_tools_completed_final_unsent'
    assert initial['read_only_final_source_eligible'] is True
    return initial


def test_F_original_strict_git_manifest_without_any_model_effect(tmp_path):
    repo=make_original_repo(tmp_path)
    with local_native_batch_provider() as (endpoint,server):
        server.first=str(repo/scenario.FIRST);server.second=str(repo/scenario.SECOND)
        folder=tmp_path/'original_F_unspent'
        prepared=run_separate_process(repo,folder,endpoint,server.model_alias,'--prepare')
        assert prepared.returncode==0,prepared.stdout+'\n'+prepared.stderr
        m=json.loads((folder/'manifest.json').read_text())
        assert m['schema']==scenario.SCHEMA
        assert set(m['oracle'])==set(scenario.FILES)
        assert m['expected_total_count']==24
        assert 'test_workers.py' in (folder/'task.txt').read_text()
        assert 'test_history_goal_reuse.py' in (folder/'task.txt').read_text()
        assert not (folder/'.original_one_use_started.json').exists()
        assert not (folder/'sessions').exists()
        assert server.requests==[]


def test_F_two_real_local_tools_then_fresh_OS_process_final_only_and_18_check_original_oracle(tmp_path):
    repo=make_original_repo(tmp_path)
    with local_native_batch_provider() as (endpoint,server):
        server.first=str(repo/scenario.FIRST);server.second=str(repo/scenario.SECOND)
        folder=tmp_path/'private_real_local_F'
        initial=stages(repo,folder,endpoint,server)
        repeated=run_separate_process(repo,folder,endpoint,server.model_alias,'--run-first',FIRST_LEASE)
        assert repeated.returncode!=0 and len(server.requests)==1
        assert 'never replay' in (repeated.stdout+repeated.stderr)
        final=run_separate_process(repo,folder,endpoint,server.model_alias,'--resume-final',FINAL_LEASE)
        assert final.returncode==0,final.stdout+'\n'+final.stderr
        assert len(server.requests)==2
        assert [m['role'] for m in server.requests[-1]['messages']]==[
            'system','user','assistant','tool','tool']
        stage2=json.loads((folder/'result.json').read_text())
        assert stage2['source_prefix_intact'] is True
        assert stage2['source_event_counts']['model_request_sent']==2
        assert stage2['source_event_counts']['tool_result']==2
        assert initial['first_process_pid']!=stage2['final_stage_process_pid']
        scenario.configure_F()
        base.MODEL=server.model_alias;scenario.MODEL=server.model_alias
        oracle.MODEL=server.model_alias
        # The verifier is READ-ONLY, cannot call the fake provider or execute
        # a tool. Verify the original source journal and two separate leases.
        report=verifier.check(repo,folder)
        assert report['status']=='verified_first_pass'
        assert report['passed']==report['total']==18
        assert report['model_request_count']==2
        assert report['actual_registered_native_tool_calls']==2
        assert report['separate_original_processes'] is True
        assert len(server.requests)==2
        # Never replay a final that could already have been sent.
        repeated_final=run_separate_process(repo,folder,endpoint,server.model_alias,
                                            '--resume-final',FINAL_LEASE)
        assert repeated_final.returncode!=0
        assert len(server.requests)==2


def test_F_original_second_stage_requires_distinct_lease_without_network_effect(tmp_path):
    repo=make_original_repo(tmp_path)
    with local_native_batch_provider() as (endpoint,server):
        server.first=str(repo/scenario.FIRST);server.second=str(repo/scenario.SECOND)
        folder=tmp_path/'private_F_lease_denied'
        stages(repo,folder,endpoint,server)
        same=run_separate_process(repo,folder,endpoint,server.model_alias,
                                  '--resume-final',FIRST_LEASE)
        assert same.returncode!=0
        assert 'NEW broker lease' in (same.stdout+same.stderr)
        assert len(server.requests)==1
        assert not (folder/'.final_once_started.json').exists()
        assert not (folder/'result.json').exists()


def test_F_original_final_provider_incomplete_stream_never_retried(tmp_path):
    repo=make_original_repo(tmp_path)
    with local_native_batch_provider() as (endpoint,server):
        server.first=str(repo/scenario.FIRST);server.second=str(repo/scenario.SECOND)
        folder=tmp_path/'private_F_uncertain'
        stages(repo,folder,endpoint,server)
        server.mode='final_no_done'
        attempt=run_separate_process(repo,folder,endpoint,server.model_alias,
                                     '--resume-final',FINAL_LEASE)
        assert attempt.returncode!=0
        assert (folder/'.final_once_started.json').exists()
        assert (folder/'result.json').exists()
        assert len(server.requests)==2
        evidence=json.loads((folder/'result.json').read_text())
        assert evidence['status']=='failed_or_unverified'
        retry=run_separate_process(repo,folder,endpoint,server.model_alias,
                                   '--resume-final',FINAL_LEASE)
        assert retry.returncode!=0
        assert len(server.requests)==2


def test_F_sensitive_looking_source_refused_before_persisting_or_contacting_model(tmp_path):
    repo=make_original_repo(tmp_path)
    # Deliberate harmless synthetic credential-shaped URL. The retained
    # original must not store raw secrets nor bypass SWAAG redaction.
    file=repo/scenario.SECOND
    file.write_text(file.read_text()+'\nDUMMY_MODEL_EXAMPLE = "http://demo:not-a-real-secret@127.0.0.1/"\n')
    subprocess.run(['git','-C',str(repo),'add','--',scenario.SECOND],check=True)
    subprocess.run(['git','-C',str(repo),'commit','-qm','Freeze redaction-bearing negative fixture'],check=True)
    with local_native_batch_provider() as (endpoint,server):
        server.first=str(repo/scenario.FIRST);server.second=str(repo/scenario.SECOND)
        folder=tmp_path/'private_sensitive_F_refused'
        attempt=run_separate_process(repo,folder,endpoint,server.model_alias,'--prepare')
        assert attempt.returncode!=0
        assert 'redacted in durable history' in attempt.stderr
        assert not folder.exists()
        assert len(server.requests)==0


def test_F_changed_original_journal_refuses_fresh_final_before_any_second_request(tmp_path):
    """A mutated source journal cannot be repaired by replaying Qwen or tools."""
    repo=make_original_repo(tmp_path)
    with local_native_batch_provider() as (endpoint,server):
        server.first=str(repo/scenario.FIRST);server.second=str(repo/scenario.SECOND)
        folder=tmp_path/'F_tampered_journal_negative'
        stages(repo,folder,endpoint,server)
        original=next((folder/'sessions').glob('*/complete_history.jsonl'))
        # Fixture-only corruption, never a live original. Simulates a changed
        # disk journal after first process exited and before fresh final.
        with original.open('ab') as out:out.write(b'\n')
        final=run_separate_process(repo,folder,endpoint,server.model_alias,
                                   '--resume-final',FINAL_LEASE)
        assert final.returncode!=0
        assert 'journal changed' in (final.stdout+final.stderr)
        assert len(server.requests)==1
        assert not (folder/'.final_once_started.json').exists()
        assert not (folder/'result.json').exists()


def test_F_incomplete_original_native_stream_does_not_produce_resumable_source(tmp_path):
    """An uncertain first provider effect is original-consumed, not recoverable."""
    repo=make_original_repo(tmp_path)
    with local_native_batch_provider() as (endpoint,server):
        server.first=str(repo/scenario.FIRST);server.second=str(repo/scenario.SECOND)
        server.mode='first_no_done'
        folder=tmp_path/'F_first_provider_stream_incomplete'
        prepared=run_separate_process(repo,folder,endpoint,server.model_alias,'--prepare')
        assert prepared.returncode==0,prepared.stderr
        first=run_separate_process(repo,folder,endpoint,server.model_alias,
                                   '--run-first',FIRST_LEASE)
        assert first.returncode!=0
        stage=json.loads((folder/'initial-stage-result.json').read_text())
        assert stage['status']=='failed_or_unverified'
        assert stage['read_only_final_source_eligible'] is False
        assert len(server.requests)==1
        assert (folder/'.original_one_use_started.json').exists()
        second=run_separate_process(repo,folder,endpoint,server.model_alias,
                                    '--run-first',FIRST_LEASE)
        assert second.returncode!=0
        final=run_separate_process(repo,folder,endpoint,server.model_alias,
                                   '--resume-final',FINAL_LEASE)
        assert final.returncode!=0
        assert len(server.requests)==1
        assert not (folder/'.final_once_started.json').exists()
