"""Bounded read-only review of original per-session derived files.

This is not a live snapshot, activation, deletion or filesystem erasure API.
The caller reviews every present source-copy file and its exact bytes. Only
projections reproducible from the verified original journal, known terminal
receipt copies and empty lock metadata are supported. Independent checkpoint
and attachment storage is not silently discarded.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import stat
from typing import Sequence

from swaag.control_retirement import CONTROL_PROJECTION_DIRS, _MAX_PROJECTION_BYTES
from swaag.history import HistoryStore
from swaag.history_deletion_admission import (
    CompositeDeletionError, _file_stamp, _MAX_RECEIPTS, _strict_receipt_json,
)
from swaag.history_deletion_candidate import _MAX_BYTES, _MAX_EVENTS
from swaag.types import HistoryEvent, SessionState
from swaag.utils import stable_json_dumps, validate_storage_identifier

_PROJECTIONS = frozenset({
    "current_state.json", "checkpoint.json", "notes.json", "reader_state.json",
    "history_index.json",
})
_LOCKS = frozenset({"controls.lock", "execution.lock"})
_HASH = re.compile(r"[0-9a-f]{64}")
_MAX_FILES = 2 * _MAX_RECEIPTS + len(_PROJECTIONS) + len(_LOCKS)


def _kind(relative_path):
    if relative_path in _PROJECTIONS:
        return "rebuild"
    if relative_path in _LOCKS:
        return "empty_lock"
    parts = relative_path.split("/")
    if len(parts) == 2 and parts[0] in CONTROL_PROJECTION_DIRS and parts[1].endswith(".json"):
        validate_storage_identifier(parts[1][:-5], label="control_id")
        return "receipt_copy"
    raise ValueError("unsupported projection review identity")


@dataclass(frozen=True, slots=True)
class ProjectionDisposition:
    """Transient exact review of a supported source copy.

    For a rebuildable projection, source_sequence names its exact reviewed
    original journal prefix. The digest is never part of a candidate fence.
    """
    relative_path: str
    expected_sha256: str
    action: str
    source_sequence: int | None = None

    def __post_init__(self):
        if (not isinstance(self.relative_path, str) or len(self.relative_path)>180
                or not isinstance(self.expected_sha256, str)
                or _HASH.fullmatch(self.expected_sha256) is None
                or self.action != _kind(self.relative_path)
                or (self.action=="rebuild" and (
                    type(self.source_sequence) is not int
                    or not 1<=self.source_sequence<=_MAX_EVENTS))
                or (self.action!="rebuild" and self.source_sequence is not None)):
            raise ValueError("invalid original projection disposition")


def scan_session_sources(session_dir: Path):
    """Recognize every session child; reject unsupported files and links.

    The canonical journal is stamped by the caller. Directory stamps cover
    exact empty-directory and entry-set changes. Nonempty code checkpoint
    directories are independent content, outside this first-generation scope.
    """
    paths = {}
    total_bytes = 0

    def add_file(path, bound):
        nonlocal total_bytes
        stamp = _file_stamp(path,directory=False,max_bytes=bound)
        total_bytes += stamp[3]
        if total_bytes>_MAX_BYTES or len(paths)>_MAX_FILES+3:
            raise CompositeDeletionError("original session copies exceed the supported inventory bound")
        paths[path]=stamp

    with os.scandir(session_dir) as entries:
        for entry in entries:
            name=entry.name
            path=session_dir/name
            if name=="complete_history.jsonl":
                continue
            if name in _PROJECTIONS:
                add_file(path,_MAX_PROJECTION_BYTES)
            elif name in _LOCKS:
                add_file(path,0)
            elif name in CONTROL_PROJECTION_DIRS:
                paths[path]=_file_stamp(path,directory=True)
                with os.scandir(path) as copies:
                    for count,copy in enumerate(copies,1):
                        if count>_MAX_RECEIPTS:
                            raise CompositeDeletionError("original receipt copies exceed the supported inventory bound")
                        _kind(name+"/"+copy.name)
                        add_file(path/copy.name,_MAX_PROJECTION_BYTES)
            elif name=="code_checkpoints":
                paths[path]=_file_stamp(path,directory=True)
                with os.scandir(path) as copies:
                    if next(copies,None) is not None:
                        raise CompositeDeletionError("independent code checkpoint storage is unsupported")
            else:
                raise CompositeDeletionError("original session contains an unsupported file or directory")
    return paths


def _read_exact_copy(path, expected_stamp):
    """Read bounded ordinary private bytes, checking exact inode and times."""
    if _file_stamp(path,directory=False,max_bytes=_MAX_PROJECTION_BYTES)!=expected_stamp:
        raise CompositeDeletionError("original projection changed before review")
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,"rb") as stream:
        def identity():
            st=os.fstat(stream.fileno())
            if (not stat.S_ISREG(st.st_mode) or st.st_uid!=os.getuid()
                    or st.st_nlink!=1 or st.st_mode & 0o077):
                raise CompositeDeletionError("original projection is unsafe")
            return (st.st_dev,st.st_ino,st.st_mode,st.st_size,st.st_mtime_ns,st.st_ctime_ns)
        if identity()!=expected_stamp:
            raise CompositeDeletionError("original projection changed during open")
        data=stream.read(_MAX_PROJECTION_BYTES+1)
        if len(data)!=expected_stamp[3] or identity()!=expected_stamp:
            raise CompositeDeletionError("original projection changed during read")
    if _file_stamp(path,directory=False,max_bytes=_MAX_PROJECTION_BYTES)!=expected_stamp:
        raise CompositeDeletionError("original projection changed after read")
    return data


def _require_exact_receipt_copy(raw, row):
    """Current enqueue/move projection schema, with historical pending status.

    Terminal SQL metadata is authoritative. A processed file can be the
    original pending JSON moved after acceptance. No arbitrary extra metadata
    or independent payload is admitted as a rebuildable copy.
    """
    payload=_strict_receipt_json(raw.decode("utf-8"))
    expected={key:row[key] for key in
              ("control_id","session_id","message","source","created_at","priority")}
    expected["authority"]=_strict_receipt_json(row["authority_json"])
    if not isinstance(payload,dict) or set(payload) not in (
            set(expected)|{"status"},set(expected)|{"status","processed_at"}):
        raise CompositeDeletionError("original receipt copy has unsupported fields")
    if any(stable_json_dumps(payload[key])!=stable_json_dumps(value)
           for key,value in expected.items()):
        raise CompositeDeletionError("original receipt copy differs from exact reviewed row")
    if payload["status"] not in ("pending",row["status"]):
        raise CompositeDeletionError("original receipt copy has inconsistent outcome")
    if "processed_at" in payload and payload["processed_at"]!=row["processed_at"]:
        raise CompositeDeletionError("original receipt copy has inconsistent timestamp")


def require_reviewed_session_projections(
    session_dir: Path, stamps: dict, original: Sequence[HistoryEvent],
    dispositions: Sequence[ProjectionDisposition], controls: Sequence[dict],
):
    """Prove every supported original file is a reviewed redundant copy.

    Render at each explicitly reviewed prefix using the ordinary pure state
    reducer and exact writer serialization. No HistoryStore is opened on the
    source. Deep-copy each event because the runtime reducer may annotate
    nested metadata. Reject unsupported independent attachments/checkpoints
    even if their canonical records would be retired.
    """
    if len(dispositions)>_MAX_FILES:
        raise CompositeDeletionError("original projection review exceeds the supported bound")
    wanted={}
    for review in dispositions:
        if not isinstance(review,ProjectionDisposition) or review.relative_path in wanted:
            raise CompositeDeletionError("invalid or duplicate original projection review")
        wanted[review.relative_path]=review
    actual={p.relative_to(session_dir).as_posix():stamp for p,stamp in stamps.items()
            if p!=session_dir and p.is_relative_to(session_dir)
            and stat.S_ISREG(stamp[2]) and p.name!="complete_history.jsonl"}
    if set(wanted)!=set(actual):
        raise CompositeDeletionError("original projection inventory is incomplete or mixed")
    # Independent content can live outside the bounded session tree. Refuse
    # references rather than treating their absence here as erasure proof.
    if any(event.event_type in {"attachment_added","code_checkpoint_created","code_checkpoint_restored"}
           for event in original):
        raise CompositeDeletionError("independent attachment or code checkpoint references are unsupported")
    prefixes={}
    retired_copy_hashes=set()
    by_id={row["control_id"]:row for row in controls}
    for path,review in wanted.items():
        raw=_read_exact_copy(session_dir/path,actual[path])
        if hashlib.sha256(raw).hexdigest()!=review.expected_sha256:
            raise CompositeDeletionError("original projection review is stale")
        # These copies are omitted from the replacement. Do not retain a
        # digest commitment to any nontrivial original copy (even one with
        # unrelated content). Empty locks and fixed empty JSON carry no
        # original private payload.
        if raw not in (b"",b"[]",b"{}",b"null"):
            retired_copy_hashes.add(review.expected_sha256)
        if review.action=="rebuild":
            if review.source_sequence>len(original):
                raise CompositeDeletionError("original projection prefix is absent")
            prefixes.setdefault(review.source_sequence,[]).append((path,review.expected_sha256))
        elif review.action=="empty_lock":
            if raw:
                raise CompositeDeletionError("nonempty lock cannot be discarded")
        else:
            row=by_id.get(Path(path).stem)
            if row is None:
                raise CompositeDeletionError("original receipt copy lacks reviewed row")
            _require_exact_receipt_copy(raw,row)
    if not prefixes:
        return retired_copy_hashes
    state=SessionState(session_id=original[0].session_id,created_at="",updated_at="",
                       config_fingerprint="",model_base_url="")
    for event in original:
        HistoryStore._apply_event(state,deepcopy(event))
        if event.sequence in prefixes:
            payloads=HistoryStore._projection_payloads(state)
            for path,digest in prefixes[event.sequence]:
                encoded=stable_json_dumps(payloads[path],indent=2).encode("utf-8")
                if len(encoded)>_MAX_PROJECTION_BYTES or hashlib.sha256(encoded).hexdigest()!=digest:
                    raise CompositeDeletionError("original projection differs from its reviewed canonical prefix")
        if event.sequence==max(prefixes):
            break
    return retired_copy_hashes
