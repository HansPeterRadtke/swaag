"""Source-frozen, once-only native AST Qwen challenge; tests contact no real model."""
from __future__ import annotations

import ast
from pathlib import Path
import subprocess

import pytest

from scripts.demos import nov29_native_broker_ast_original_oneuse as challenge
from scripts.demos import verify_nov29_native_broker_ast_original_oneuse as oracle


@pytest.fixture(autouse=True)
def private_test_model(monkeypatch):
    # Synthetic RFC1918 example, not the user's private overlay endpoint.
    monkeypatch.setenv('SWAAG_BROKERED_NATIVE_MODEL_URL','http://10.9.1.7:14833')
    monkeypatch.setattr(challenge,'URL','http://10.9.1.7:14833/v1')
    monkeypatch.setattr(oracle,'URL','http://10.9.1.7:14833/v1')


def isolated_source(tmp_path: Path) -> Path:
    repo=tmp_path/'source'
    repo.mkdir()
    upstream=Path(__file__).resolve().parents[1]
    for source_name in challenge.ORIGINAL_SOURCES:
        dest=repo/source_name
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes((upstream/source_name).read_bytes())
    subprocess.run(['git','init','-q',str(repo)],check=True)
    subprocess.run(['git','-C',str(repo),'config','user.email','test@example.invalid'],check=True)
    subprocess.run(['git','-C',str(repo),'config','user.name','Isolated Native AST Test'],check=True)
    subprocess.run(['git','-C',str(repo),'add','tests','src'],check=True)
    subprocess.run(['git','-C',str(repo),'commit','-qm','Synthetic original source for AST test'],check=True)
    return repo


def test_new_native_AST_original_task_exact_source_and_source_derived_count(tmp_path,monkeypatch):
    repo=isolated_source(tmp_path)
    folder=tmp_path/'original'
    manifest=challenge.prepare(repo,folder)
    assert manifest['schema']==challenge.SCHEMA
    assert manifest['model']==challenge.MODEL
    assert manifest['source_revision']==challenge.git(repo,'rev-parse','HEAD')
    assert manifest['read_roots']==[str(repo)]
    assert manifest['side_effect_tools_allowed'] is False
    assert manifest['tool_name']=='python_source_structure'
    assert (folder/'config.toml').read_text().count('allow_side_effect_tools = false')==1
    assert (folder/'config.toml').read_text().count('allow_stateful_tools = true')==1
    parsed=ast.parse((repo/challenge.TARGET).read_bytes())
    names=[n.name for n in parsed.body if isinstance(n,ast.FunctionDef) and n.name.startswith('test_')]
    assert manifest['oracle']['test_count']==len(names)
    assert manifest['oracle']['first_test_name']==names[0]
    assert str(manifest['oracle']['test_count']) not in (folder/'task.txt').read_text()
    assert challenge.verify_preflight(repo,folder)==manifest
    assert not (folder/'.one_use_started.json').exists()
    monkeypatch.delenv(challenge.OPT_IN,raising=False)
    with pytest.raises(ValueError,match='opt-in absent'):
        challenge.run_once(repo,folder,'rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa')
    assert not (folder/'.one_use_started.json').exists()
    with pytest.raises(FileNotFoundError):
        oracle.check(repo,folder)


def test_oneuse_denies_changed_source_and_original_possible_model_effect(tmp_path):
    repo=isolated_source(tmp_path)
    folder=tmp_path/'original'
    challenge.prepare(repo,folder)
    path=repo/challenge.TARGET
    path.write_bytes(path.read_bytes()+b'\n# Independent concurrent source edit.\n')
    with pytest.raises(ValueError,match='dirty source'):
        challenge.verify_preflight(repo,folder)
    # Source is still a distinct new task; a once-started immutable marker
    # cannot be recycled for another provider request.
    subprocess.run(['git','-C',str(repo),'restore','--',challenge.TARGET],check=True)
    assert challenge.verify_preflight(repo,folder)
    (folder/'.one_use_started.json').write_text('{"possible_sent":true}\n')
    with pytest.raises(ValueError,match='do not replay'):
        challenge.verify_preflight(repo,folder)


def test_original_native_AST_tool_real_local_http_and_oracle_rejects_unsupported_final_claim(
    tmp_path,monkeypatch,
):
    from swaag.native_loopback_agent import NativeBrokerAdmission
    from tests.test_native_loopback_agent import local_native_provider
    from swaag.native_broker_agent import _OWNER
    repo=isolated_source(tmp_path)
    with local_native_provider() as (base,server):
        server.mode='python_source_structure'
        server.source_path=str(repo/challenge.TARGET)
        monkeypatch.setattr(challenge,'MODEL',server.model_alias)
        monkeypatch.setattr(oracle,'MODEL',server.model_alias)
        monkeypatch.setattr(challenge,'URL',base+'/v1')
        monkeypatch.setattr(oracle,'URL',base+'/v1')
        monkeypatch.setattr('swaag.native_loopback_agent._broker_private_native_root',lambda:base)
        monkeypatch.setattr(challenge,'_broker_private_native_root',lambda:base)
        permit=NativeBrokerAdmission(owner=_OWNER,
            lease_id='rb_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
            model_alias=server.model_alias,base_url=base,verified_at='synthetic_only')
        monkeypatch.setattr('swaag.native_broker_agent.verify_shared_broker_admission',
                            lambda *args,**kwargs:permit)
        monkeypatch.setattr(challenge,'verify_shared_broker_admission',lambda *args,**kwargs:permit)
        monkeypatch.setattr('swaag.native_loopback_agent._native_model_root',lambda *args,**kwargs:base)
        evidence=tmp_path/'real-local-simulated-model'
        challenge.prepare(repo,evidence)
        monkeypatch.setenv(challenge.OPT_IN,'1')
        assert challenge.run_once(repo,evidence,permit.lease_id)==0
        assert server.http_completions==2
        verdict=oracle.check(repo,evidence)
        # The synthetic provider's final sentence contains only the count,
        # never the first test function's name; even a provider finish=stop
        # MUST NOT be accepted as an accurate completed user request.
        assert verdict['status']=='failed_or_unverified'
        assert verdict['checks']['real_single_registered_source_inspection_exact_original_count_and_hash']
        assert verdict['checks']['real_scoped_source_file_read_evidence']
        assert verdict['checks']['provider_function_id_matches_real_tool_and_native_final_messages']
        assert not verdict['checks']['accepted_final_stream_and_exact_supported_answer']
        assert verdict['input_roles']==[['system','user'],['system','user','assistant','tool']]
        assert server.http_completions==2
        with pytest.raises(ValueError,match='do not replay'):
            challenge.verify_preflight(repo,evidence)
