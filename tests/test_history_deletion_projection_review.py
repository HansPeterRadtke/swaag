"""Known source-copy boundary regressions, entirely synthetic originals."""
from dataclasses import replace
import hashlib
import json
import os

import pytest

from swaag.history import HistoryStore, HistoryDeletionGapError
from swaag.history_deletion_candidate import DeletionCandidateError
from swaag.history_deletion_review import compile_reviewed_mixed_deletion
from tests.test_history_deletion_mixed import build, tree, SID, ERASE, KEEP


@pytest.mark.parametrize("damage",[
    "unknown_file","unknown_directory","atomic_scratch","symlink_projection",
    "hardlink_projection","nonempty_lock","nonempty_code_checkpoint","symlink_directory",
])
def test_existing_review_refuses_unaccounted_session_source(tmp_path,damage):
    root,review,_=build(tmp_path)
    session=root/SID
    if damage=="unknown_file":
        (session/"unexpected.json").write_text(json.dumps({"content":ERASE}))
    elif damage=="unknown_directory":
        p=session/"unreviewed";p.mkdir();(p/"copy.txt").write_text(ERASE)
    elif damage=="atomic_scratch":
        (session/".current_state.json.interrupted.tmp").write_text(ERASE)
    elif damage=="symlink_projection":
        (session/"current_state.json").unlink()
        external=tmp_path/"outside.json";external.write_text(ERASE)
        (session/"current_state.json").symlink_to(external)
    elif damage=="hardlink_projection":
        external=tmp_path/"outside.json";external.write_text(ERASE)
        (session/"current_state.json").unlink()
        os.link(external,session/"current_state.json")
    elif damage=="nonempty_lock":
        (session/"controls.lock").write_text(ERASE)
    elif damage=="nonempty_code_checkpoint":
        p=session/"code_checkpoints";p.mkdir();(p/"checkpoint.bin").write_text(ERASE)
    else:
        external=tmp_path/"outside";external.mkdir()
        (session/"code_checkpoints").symlink_to(external,target_is_directory=True)
    before=tree(root)
    with pytest.raises(DeletionCandidateError):
        compile_reviewed_mixed_deletion(root,**review)
    assert tree(root)==before and not (tmp_path/"candidate").exists()


from dataclasses import asdict
from swaag.history_deletion_candidate import EventDisposition
from swaag.history_deletion_admission import (
    CompositeDeletionError, CompositeDeletionFence,
    stage_composite_deletion_candidate, require_composite_deletion_candidate,
)
from swaag.history_deletion_review import compile_reviewed_projected_deletion
from swaag.history_deletion_projections import ProjectionDisposition
from swaag.types import Note, ReaderState, AttachmentReference, CodeCheckpoint
from swaag.utils import utc_now_iso

PROJECTIONS={"current_state.json","checkpoint.json","notes.json","reader_state.json","history_index.json"}
LOCKS={"controls.lock","execution.lock"}
NOTE_TEXT="SYNTHETIC_UNRELATED_NOTE_TO_PRESERVE"
READER_TEXT="SYNTHETIC_UNRELATED_READER_TO_PRESERVE"


def refresh_events(store,review):
    events=store.read_history(SID)
    retired={item.sequence for item in review["event_dispositions"] if item.retire}
    review["event_dispositions"]=[EventDisposition(e.sequence,e.hash,e.sequence in retired) for e in events]
    return events


def add_meaningful_state(root,review):
    store=HistoryStore(root)
    state=store.rebuild_from_history(SID,prefer_checkpoint=False)
    now=utc_now_iso()
    note=Note("note_fixture","Independent note",NOTE_TEXT,now,now)
    store.record_event(state,"note_added",{"note":asdict(note)})
    reader=ReaderState("reader_fixture","buffer","fixture-buffer",0,200,0,False,
                       last_chunk=READER_TEXT,updated_at=now)
    store.record_event(state,"reader_opened",{"reader_state":asdict(reader)})
    return refresh_events(store,review)


def inventory(root,events,prefixes=None):
    """Independent fixture-side exact file review, not the implementation scanner."""
    prefixes=prefixes or {}
    session=root/SID
    result=[]
    for path in sorted(session.rglob("*")):
        if not path.is_file() or path.name=="complete_history.jsonl":
            continue
        rel=path.relative_to(session).as_posix()
        if rel in PROJECTIONS:
            action,seq="rebuild",prefixes.get(rel,len(events))
        elif rel in LOCKS:
            action,seq="empty_lock",None
        elif path.parent.name in {"control_inbox","control_processed"}:
            action,seq="receipt_copy",None
        else:
            raise AssertionError("Unexpected fixture source file")
        result.append(ProjectionDisposition(rel,hashlib.sha256(path.read_bytes()).hexdigest(),action,seq))
    return result


def test_complete_projection_review_preserves_canonical_notes_and_readers(tmp_path):
    root,review,_=build(tmp_path)
    events=add_meaningful_state(root,review)
    # Exercise both generations of lock metadata. The stable empty lock
    # lives outside the removable session tree; an explicitly retained
    # legacy lock must still receive its exact projection disposition.
    from swaag.session_lock import SESSION_CONTROL_LOCK_DIRECTORY
    stable_lock=root/SESSION_CONTROL_LOCK_DIRECTORY/SID
    assert stable_lock.is_file() and stable_lock.read_bytes()==b""
    (root/SID/"controls.lock").touch(mode=0o600)
    copies=inventory(root,events)
    assert {c.relative_path for c in copies}>=PROJECTIONS|{"controls.lock"}
    before=tree(root)
    source_hashes=[e.hash for e in events]
    candidate,fence,controls,ops=compile_reviewed_projected_deletion(
        root,**review,projection_dispositions=copies)
    assert tree(root)==before and [e.hash for e in events]==source_hashes
    dest=tmp_path/"candidate"
    stage_composite_deletion_candidate(dest,candidate,fence,
                                       retained_controls=controls,retained_operations=ops)
    independently_reviewed=CompositeDeletionFence.from_payload(fence.to_payload())
    require_composite_deletion_candidate(dest,independently_reviewed)
    assert tree(root)==before
    assert {p.name for p in (dest/SID).iterdir()}=={"complete_history.jsonl"}
    for kind,marker in (("note_added",NOTE_TEXT),("reader_opened",READER_TEXT)):
        a=next(e for e in events if e.type==kind)
        b=next(e for e in candidate if e.type==kind)
        assert a.payload==b.payload and a.id==b.id and marker in json.dumps(b.payload)
    assert all(ERASE.encode() not in p.read_bytes() for p in dest.rglob("*") if p.is_file())
    manifest=json.dumps(fence.to_payload())
    assert all(d.expected_sha256 not in manifest for d in copies if d.action=="rebuild")
    # Staging is deliberately not executable, even for an unrelated retained note.
    with pytest.raises(HistoryDeletionGapError):
        HistoryStore(dest).rebuild_from_history(SID)


def test_exact_stale_projection_prefix_is_supported_only_when_reviewed(tmp_path):
    root,review,events=build(tmp_path)
    path=root/SID/"current_state.json"
    old=path.read_bytes()
    prefix=len(events)
    events=add_meaningful_state(root,review)
    path.write_bytes(old)
    copies=inventory(root,events,{"current_state.json":prefix})
    before=tree(root)
    candidate,fence,controls,ops=compile_reviewed_projected_deletion(
        root,**review,projection_dispositions=copies)
    assert tree(root)==before
    assert any(e.type=="note_added" and NOTE_TEXT in json.dumps(e.payload) for e in candidate)
    wrong=[replace(d,source_sequence=len(events)) if d.relative_path=="current_state.json" else d
           for d in copies]
    with pytest.raises(CompositeDeletionError):
        compile_reviewed_projected_deletion(root,**review,projection_dispositions=wrong)
    assert tree(root)==before


@pytest.mark.parametrize("damage",[
    "missing","extra","duplicate","stale_bytes","wrong_prefix","unbound_state",
    "unbound_note","unbound_reader","legacy_metadata","legacy_hidden_timestamp",
    "legacy_nested_type","removed_file","added_file",
])
def test_explicit_projection_review_rejects_stale_or_unproven_copies(tmp_path,damage):
    root,review,_=build(tmp_path)
    events=add_meaningful_state(root,review)
    copies=inventory(root,events)
    session=root/SID
    if damage=="missing":
        copies.pop()
    elif damage=="extra":
        copies.append(ProjectionDisposition("execution.lock",hashlib.sha256(b"").hexdigest(),"empty_lock"))
    elif damage=="duplicate":
        copies.append(copies[0])
    elif damage=="stale_bytes":
        (session/"current_state.json").write_text("{}")
    elif damage=="wrong_prefix":
        copies=[replace(d,source_sequence=1) if d.relative_path=="notes.json" else d for d in copies]
    elif damage in {"unbound_state","unbound_note","unbound_reader"}:
        path=session/{"unbound_state":"current_state.json","unbound_note":"notes.json","unbound_reader":"reader_state.json"}[damage]
        raw=json.loads(path.read_bytes())
        if isinstance(raw,list):
            raw.append({"content":"independent unjournaled data"})
        else:
            raw["independent"]="unreviewed data not in journal"
        path.write_text(json.dumps(raw))
        copies=inventory(root,events)
    elif damage in {"legacy_metadata","legacy_hidden_timestamp","legacy_nested_type"}:
        path=next((session/"control_processed").glob("*.json"))
        raw=json.loads(path.read_bytes())
        if damage=="legacy_metadata":
            raw["created_at"]="independent metadata payload"
        elif damage=="legacy_hidden_timestamp":
            raw["processed_at"]="independent payload"
        else:
            raw["priority"]=False
        path.write_text(json.dumps(raw))
        copies=inventory(root,events)
    elif damage=="removed_file":
        (session/"notes.json").unlink()
    else:
        (session/"execution.lock").write_bytes(b"")
    before=tree(root)
    with pytest.raises(CompositeDeletionError):
        compile_reviewed_projected_deletion(root,**review,projection_dispositions=copies)
    assert tree(root)==before


@pytest.mark.parametrize("event_type",["attachment_added","code_checkpoint_created"])
def test_independent_external_reference_is_not_a_rebuildable_projection(tmp_path,event_type):
    root,review,_=build(tmp_path)
    store=HistoryStore(root)
    state=store.rebuild_from_history(SID,prefer_checkpoint=False)
    now=utc_now_iso()
    if event_type=="attachment_added":
        payload={"attachment":asdict(AttachmentReference(
            "attachment_fixture","fixture.bin","application/octet-stream",5,"a"*64,
            "fixture-independent-storage",now,"fixture"))}
    else:
        payload={"checkpoint":asdict(CodeCheckpoint(
            "checkpoint_fixture","fixture",now,"fixture-workspace","fixture-independent-storage"))}
    store.record_event(state,event_type,payload)
    events=refresh_events(store,review)
    copies=inventory(root,events)
    before=tree(root)
    with pytest.raises(CompositeDeletionError,match="independent attachment or code checkpoint"):
        compile_reviewed_projected_deletion(root,**review,projection_dispositions=copies)
    assert tree(root)==before


@pytest.mark.parametrize("path,action,sequence",[
    ("../notes.json","rebuild",1),
    ("control_processed/../other.json","receipt_copy",None),
    ("control_inbox/.json","receipt_copy",None),
    ("notes.json","empty_lock",None),
    ("notes.json","rebuild",True),
    ("controls.lock","empty_lock",1),
    ("notes.json","rebuild",0),
])
def test_invalid_projection_review_identity(path,action,sequence):
    with pytest.raises(ValueError):
        ProjectionDisposition(path,"a"*64,action,sequence)


@pytest.mark.parametrize("destination",["canonical","retained_receipt"])
def test_retired_projection_hash_cannot_survive_as_content_commitment(tmp_path,destination):
    from tests.test_history_deletion_mixed import mutate,review_rows,KEEP_OP
    root,review,events=build(tmp_path)
    path=root/SID/"current_state.json"
    old=path.read_bytes()
    prefix=len(events)
    assert ERASE.encode() in old
    digest=hashlib.sha256(old).hexdigest()
    if destination=="canonical":
        store=HistoryStore(root)
        state=store.rebuild_from_history(SID,prefer_checkpoint=False)
        store.record_event(state,"error",{"operation":"fixture","error_type":"Fixture","error":digest})
        events=refresh_events(store,review)
        path.write_bytes(old)
    else:
        mutate(root,"orchestrator_operations.sqlite3",
               "UPDATE operations SET result_json=? WHERE operation_id=?",
               (json.dumps({"source_projection_hash":digest}),KEEP_OP))
        review_rows(root,review)
    copies=inventory(root,events,{"current_state.json":prefix})
    before=tree(root)
    with pytest.raises(DeletionCandidateError,match="erased or superseded source identity"):
        compile_reviewed_projected_deletion(root,**review,projection_dispositions=copies)
    assert tree(root)==before


def test_projection_change_during_review_refused_even_with_restored_mtime(tmp_path,monkeypatch):
    from swaag import history_deletion_review as reviewer
    root,review,_=build(tmp_path)
    events=add_meaningful_state(root,review)
    copies=inventory(root,events)
    path=root/SID/"notes.json"
    previous=path.read_bytes()
    stamp=path.stat()
    original=reviewer.require_reviewed_session_projections
    def changed(*args,**kwargs):
        result=original(*args,**kwargs)
        modified=previous.replace(NOTE_TEXT.encode(),b"x"*len(NOTE_TEXT))
        assert len(modified)==len(previous) and modified!=previous
        path.write_bytes(modified)
        os.utime(path,ns=(stamp.st_atime_ns,stamp.st_mtime_ns))
        return result
    monkeypatch.setattr(reviewer,"require_reviewed_session_projections",changed)
    with pytest.raises(CompositeDeletionError,match="changed during receipt review"):
        compile_reviewed_projected_deletion(root,**review,projection_dispositions=copies)
    assert path.read_bytes()!=previous
    assert not (tmp_path/"candidate").exists()


def test_explicit_empty_source_projection_inventory_is_not_inferred(tmp_path):
    root,review,events=build(tmp_path)
    for p in (root/SID).iterdir():
        if p.name in PROJECTIONS:p.unlink()
    copies=inventory(root,events)
    before=tree(root)
    assert all(d.action!="rebuild" for d in copies)
    candidate,fence,controls,ops=compile_reviewed_projected_deletion(
        root,**review,projection_dispositions=copies)
    assert candidate and controls and ops and tree(root)==before
    with pytest.raises(CompositeDeletionError):
        compile_reviewed_projected_deletion(root,**review,projection_dispositions=[])
    with pytest.raises(TypeError):
        compile_reviewed_projected_deletion(root,**review,projection_dispositions=None)
