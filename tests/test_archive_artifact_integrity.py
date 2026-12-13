"""Private archive fixtures: never retire an original on filename agreement alone."""
from pathlib import Path
import hashlib
import json
import os

import pytest

from swaag.environment.artifacts import TextArtifactStore
from swaag.history import HistoryStore
from swaag.session_lock import session_execution_lock


SID="archive_artifact_fixture"
ORIGINAL="private original artifact ä中\r\n"
OTHER="different replacement fixture"


def snapshot(root):
    return {str(p.relative_to(root)):p.read_bytes() for p in root.rglob("*")
            if p.is_file() and not p.is_symlink()}


def build(tmp_path):
    root=tmp_path/"sessions"
    history=HistoryStore(root)
    state=history.create(session_id=SID,config_fingerprint="fixture",model_base_url="fixture")
    store=TextArtifactStore(root,SID)
    artifact=store.create(ORIGINAL,kind="fixture")
    history.record_event(state,"error",{"operation":"fixture","error_type":"Fixture","error":"private archive marker"})
    return root,history,state,store,artifact


@pytest.mark.parametrize("damage",[
    "archive_bytes","self_consistent_replacement","archive_kind","active_bytes",
    "active_extra","archive_extra","archive_symlink","archive_hardlink","wrong_locator",
])
def test_existing_archive_mismatch_preserves_active_original(tmp_path,damage):
    root,history,state,store,artifact=build(tmp_path)
    assert store.archive()==1
    text=store.archive_root/(artifact.artifact_id+".txt")
    meta=store.archive_root/(artifact.artifact_id+".json")
    if damage=="archive_bytes":
        text.chmod(0o600);text.write_text(OTHER)
    elif damage=="self_consistent_replacement":
        text.chmod(0o600);text.write_text(OTHER)
        meta.chmod(0o600);d=json.loads(meta.read_text())
        d.update(size_chars=len(OTHER),sha256=hashlib.sha256(OTHER.encode()).hexdigest())
        meta.write_text(json.dumps(d))
    elif damage=="archive_kind":
        meta.chmod(0o600);d=json.loads(meta.read_text());d["kind"]="different fixture";meta.write_text(json.dumps(d))
    elif damage=="active_bytes":
        Path(artifact.path).write_text(OTHER)
    elif damage=="active_extra":
        (store.root/"unknown-copy").write_text("preserve unknown active bytes")
    elif damage=="archive_extra":
        (store.archive_root/"unknown-copy").write_text("preserve unknown archived bytes")
    elif damage in {"archive_symlink","archive_hardlink"}:
        saved=tmp_path/"preserved.txt";text.rename(saved)
        if damage=="archive_symlink":text.symlink_to(saved)
        else:os.link(saved,text)
    elif damage=="wrong_locator":
        meta.chmod(0o600);d=json.loads(meta.read_text());d["path"]=artifact.path;meta.write_text(json.dumps(d))
    with session_execution_lock(history,SID):
        pass
    before=snapshot(root/SID)
    archived=snapshot(store.archive_root)
    with pytest.raises((ValueError,OSError)):
        history.archive_session(SID,remove_active=True)
    assert snapshot(root/SID)==before
    assert snapshot(store.archive_root)==archived
    assert history.history_path(SID).exists()


def test_unreconciled_staging_is_preserved(tmp_path):
    root,history,state,store,artifact=build(tmp_path)
    stage=store.archive_root.with_name(SID+".tmp")
    stage.mkdir(parents=True)
    (stage/"old-evidence").write_text("unreconciled fixture")
    with session_execution_lock(history,SID):
        pass
    before=snapshot(root/SID)
    with pytest.raises(ValueError,match="staging"):
        history.archive_session(SID,remove_active=True)
    assert snapshot(root/SID)==before
    assert (stage/"old-evidence").read_text()=="unreconciled fixture"
    assert not store.archive_root.exists()


def test_verified_archive_roundtrip_exact_artifacts_and_history(tmp_path):
    root,history,state,store,artifact=build(tmp_path)
    raw=("ä中🙂\r\n"*4096).encode()+b"\xff\r\nEND"
    source=tmp_path/"raw.bin";source.write_bytes(raw)
    binary=store.create_from_file(source,kind="binary fixture")
    expected=history.read_history(SID)
    first=history.archive_session(SID,remove_active=True)
    assert first["artifact_count"]==2
    assert not (root/SID).exists()
    fresh=HistoryStore(root);read=TextArtifactStore(root,SID)
    assert fresh.read_history(SID)==expected
    assert fresh.rebuild_from_history(SID,prefer_checkpoint=False).event_count==len(expected)
    assert read.read(artifact.artifact_id,max_chars=100)["text"]==ORIGINAL
    archived_binary=read.get(binary.artifact_id)
    assert Path(archived_binary.path).read_bytes()==raw
    assert read.read(binary.artifact_id,start_offset=len(raw.decode("utf-8",errors="replace"))-5,max_chars=8)["text"]==raw.decode("utf-8",errors="replace")[-5:]
    before=snapshot(store.archive_root)
    assert fresh.archive_session(SID,remove_active=True)["artifact_count"]==2
    assert snapshot(store.archive_root)==before
    assert not (root/SID).exists()


def test_idempotent_archive_readback_refuses_corrupt_retained_artifact(tmp_path):
    root,history,state,store,artifact=build(tmp_path)
    history.archive_session(SID,remove_active=True)
    text=store.archive_root/(artifact.artifact_id+".txt")
    text.chmod(0o600);text.write_text(OTHER)
    before=snapshot(store.archive_root)
    with pytest.raises(ValueError,match="integrity"):
        HistoryStore(root).archive_session(SID,remove_active=True)
    assert snapshot(store.archive_root)==before
    assert not (root/SID).exists()
