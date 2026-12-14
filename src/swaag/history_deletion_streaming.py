"""Bounded streaming review, staging and admission of a closed canonical journal.

This separate offline path preserves the small-generation compiler's exact
review rules, but never accumulates its complete source or result payloads.
It requires a private quiescent original and independent source digest.
Neither the new byte fence nor a local quarantine marker grants deletion or
restore authority. Composite/derivative stores, later generations, live
execution, arbitrary concurrent writers and physical erasure are not admitted.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Sequence

from swaag.events import (
    DELETION_CANDIDATE_MANIFEST, HISTORY_DELETION_GAP, EventSchemaError,
    compute_event_hash, verify_event_integrity,
)
from swaag.history_deletion_admission import _file_stamp, _require_directory_entries
from swaag.history_deletion_candidate import (
    CanonicalDeletionFence, DeletionCandidateError, EventDisposition,
    _DELETION_ID, _EVENT_ID, _HASH, _MAX_EVENTS, _MAX_MANIFEST_BYTES,
    _PROJECTIONS, _check_retained, _encoded, _sync_directory, _write_new,
)
from swaag.history_quarantine import deletion_candidate_observed
from swaag.types import HistoryEvent
from swaag.utils import stable_json_dumps, validate_storage_identifier


# The total-byte envelope is independent of the legacy all-in-memory bound.
# Event/identity and selected-text limits are also independent, preventing
# a large source from silently making the review metadata unbounded.
_MAX_STREAM_BYTES = 256 * 1024 * 1024
_MAX_RECORD_BYTES = 8 * 1024 * 1024
_MAX_SELECTED_BYTES = 8 * 1024 * 1024
_MAX_SELECTED_MESSAGES = 256
_MAX_WINDOW_EVENTS = 256
_MAX_WINDOW_BYTES = 8 * 1024 * 1024
_INCOMPLETE = b'{"state":"streaming_deletion_staging_incomplete"}\n'


@dataclass(frozen=True, slots=True)
class StreamingCanonicalDeletionFence:
    """Independent canonical generation and exact complete sanitized bytes."""

    canonical: CanonicalDeletionFence
    byte_count: int
    sha256: str

    def __post_init__(self):
        if (not isinstance(self.canonical, CanonicalDeletionFence)
                or type(self.byte_count) is not int
                or not 1 <= self.byte_count <= _MAX_STREAM_BYTES
                or not isinstance(self.sha256, str)
                or _HASH.fullmatch(self.sha256) is None):
            raise ValueError("invalid streaming canonical deletion fence")

    def to_payload(self):
        return {"version": 1, "canonical": self.canonical.to_payload(),
                "byte_count": self.byte_count, "sha256": self.sha256}

    @classmethod
    def from_payload(cls, payload):
        if (not isinstance(payload, dict)
                or set(payload) != {"version", "canonical", "byte_count", "sha256"}
                or type(payload["version"]) is not int or payload["version"] != 1):
            raise ValueError("invalid streaming canonical deletion fence")
        return cls(CanonicalDeletionFence.from_payload(payload["canonical"]),
                   payload["byte_count"], payload["sha256"])


def load_external_streaming_deletion_fence(
    path: Path, *, candidate_root: Path,
) -> StreamingCanonicalDeletionFence:
    """Load an operator-supplied fence outside the candidate, without writes.

    A separate location is a mechanical boundary, not proof of provenance.
    The caller must independently retain and trust the actual fence bytes.
    """
    path = Path(path).expanduser().absolute()
    root = Path(candidate_root).expanduser().absolute()
    try:
        if (root.resolve() != root or path.resolve() != path
                or path.is_relative_to(root)
                or deletion_candidate_observed(path.parent)):
            raise DeletionCandidateError("trusted fence must be separate from quarantined storage")

        def unique_object(pairs):
            obj = {}
            for key, value in pairs:
                if key in obj:
                    raise ValueError("duplicate fence key")
                obj[key] = value
            return obj

        with _closed_stream(path, _MAX_MANIFEST_BYTES) as (stream, stamp):
            raw = stream.read(_MAX_MANIFEST_BYTES + 1)
            if len(raw) != stamp[4]:
                raise DeletionCandidateError("trusted fence extent changed")
            return StreamingCanonicalDeletionFence.from_payload(
                json.loads(raw, object_pairs_hook=unique_object))
    except (OSError, ValueError, TypeError, KeyError, RecursionError, RuntimeError) as exc:
        # Keep the error content-free; malformed private input is not a log.
        raise DeletionCandidateError("external streaming deletion fence is unverified") from None


def _identity(s, maximum):
    if (not stat.S_ISREG(s.st_mode) or s.st_uid != os.getuid()
            or s.st_mode & 0o077 or s.st_nlink != 1
            or not 0 < s.st_size <= maximum):
        raise DeletionCandidateError("closed stream is unsafe or outside the supported extent")
    return (s.st_dev, s.st_ino, s.st_mode, s.st_nlink, s.st_size,
            s.st_mtime_ns, s.st_ctime_ns, s.st_uid)


def _stamp(path, maximum):
    if path.resolve() != path:
        raise DeletionCandidateError("closed stream path is indirect")
    return _identity(path.lstat(), maximum)


@contextmanager
def _closed_stream(path, maximum, expected=None):
    before = _stamp(path, maximum)
    if expected is not None and before != expected:
        raise DeletionCandidateError("closed stream changed before reading")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        if _identity(os.fstat(stream.fileno()), maximum) != before:
            raise DeletionCandidateError("closed stream changed during open")
        yield stream, before
        if _identity(os.fstat(stream.fileno()), maximum) != before:
            raise DeletionCandidateError("closed stream changed during reading")
    if _stamp(path, maximum) != before:
        raise DeletionCandidateError("closed stream changed after reading")


def _events(stream, size, session_id, *, allow_gaps, digest):
    """Validate one exact record at a time; bound record, extent and identity set."""
    total = 0
    previous = None
    ids = set()
    sequence = 0
    while line := stream.readline(_MAX_RECORD_BYTES + 1):
        total += len(line)
        sequence += 1
        if (len(line) > _MAX_RECORD_BYTES or total > size
                or sequence > _MAX_EVENTS or not line.endswith(b"\n")):
            raise DeletionCandidateError("stream record or extent exceeds the supported bound")
        digest.update(line)
        try:
            event = HistoryEvent(**json.loads(line))
            if (event.session_id != session_id or type(event.sequence) is not int
                    or event.sequence != sequence or type(event.version) is not int
                    or not isinstance(event.id, str)
                    or _EVENT_ID.fullmatch(event.id) is None or event.id in ids):
                raise DeletionCandidateError("stream event identity is mixed, missing or invalid")
            stamp = datetime.fromisoformat(event.timestamp)
            if stamp.utcoffset() is None:
                raise ValueError("timestamp has no offset")
            verify_event_integrity(event, previous)
            # Reject duplicate/discarded keys, extra whitespace and truncated
            # records, even when a decoded dictionary would verify.
            if line != _encoded(event):
                raise DeletionCandidateError("stream event is not the exact canonical encoding")
        except (EventSchemaError, ValueError, TypeError, KeyError, OverflowError, RecursionError):
            raise DeletionCandidateError("stream event integrity is unverified") from None
        if ((sequence == 1) != (event.type == "session_created")
                or (sequence == 1 and event.payload.get("session_id") != session_id)):
            raise DeletionCandidateError("stream session creation identity is invalid")
        if not allow_gaps and event.type == HISTORY_DELETION_GAP:
            raise DeletionCandidateError("multiple deletion generations are not yet supported")
        ids.add(event.id)
        previous = event.hash
        yield event
    if not sequence or total != size:
        raise DeletionCandidateError("stream has missing or incomplete bytes")


def _review(source, session_id, dispositions, selected, source_sha256):
    count = len(dispositions)
    if not 1 < count <= _MAX_EVENTS:
        raise DeletionCandidateError("every source event requires a bounded exact review")
    # Freeze caller-owned lists before the first read.
    reviewed = tuple(dispositions)
    if any(not isinstance(item, EventDisposition) or item.sequence != i
           for i, item in enumerate(reviewed, 1)):
        raise DeletionCandidateError("reviewed event disposition is stale or out of order")
    retired = {item.sequence for item in reviewed if item.retire}
    if (1 in retired or not 1 <= len(selected) <= _MAX_SELECTED_MESSAGES
            or any(type(seq) is not int or seq not in retired for seq in selected)
            or len(set(selected)) != len(selected)):
        raise DeletionCandidateError("selected messages must be exactly retired within the review bound")
    selected = set(selected)
    texts = []
    text_bytes = 0
    first_change = min(retired)
    changed_hashes = set()
    retired_ids = set()
    actual_count = 0
    digest = hashlib.sha256()
    if deletion_candidate_observed(source.parent):
        raise DeletionCandidateError("original stream is quarantined")
    with _closed_stream(source, _MAX_STREAM_BYTES) as (stream, stamp):
        for event in _events(stream, stamp[4], session_id, allow_gaps=False, digest=digest):
            actual_count = event.sequence
            if (actual_count > count
                    or reviewed[actual_count - 1].expected_hash != event.hash):
                raise DeletionCandidateError("reviewed event disposition is stale or out of order")
            if actual_count >= first_change:
                changed_hashes.add(event.hash)
            if actual_count not in retired:
                continue
            retired_ids.add(event.id)
            message = event.payload.get("message")
            visible = (event.type == "message_added" and isinstance(message, dict)
                       and message.get("role") in {"user", "assistant"}
                       and not (isinstance(message.get("metadata"), dict)
                                and message["metadata"].get("internal_action") is True))
            if actual_count in selected:
                if (not visible or not isinstance(message.get("content"), str)
                        or not message["content"]
                        or not isinstance(message.get("metadata", {}), dict)):
                    raise DeletionCandidateError("selection is not a visible original message")
                text = message["content"]
                text_bytes += len(text.encode("utf-8"))
                if text_bytes > _MAX_SELECTED_BYTES:
                    raise DeletionCandidateError("selected text exceeds the bounded review memory")
                texts.append(text)
                changed_hashes.add(hashlib.sha256(text.encode("utf-8")).hexdigest())
            elif visible:
                raise DeletionCandidateError("retiring another visible message requires its explicit selection")
    if (actual_count != count or digest.hexdigest() != source_sha256
            or len(texts) != len(selected) or deletion_candidate_observed(source.parent)):
        raise DeletionCandidateError("source bytes or exact review differ from independent authority")
    return stamp, reviewed, retired, retired_ids, changed_hashes, tuple(texts), min(selected)


def _verify_journal(path, expected, window=None):
    digest = hashlib.sha256()
    canonical = expected.canonical
    gaps = []
    count = 0
    tail = None
    retained = []
    retained_bytes = 0
    with _closed_stream(path, _MAX_STREAM_BYTES) as (stream, stamp):
        if stamp[4] != expected.byte_count:
            raise DeletionCandidateError("stream byte extent differs from trusted fence")
        for event in _events(stream, stamp[4], canonical.session_id, allow_gaps=True, digest=digest):
            count = event.sequence
            tail = event.hash
            if event.type == HISTORY_DELETION_GAP:
                gaps.append(event.sequence)
                if event.payload != {"deletion_id": canonical.deletion_id} or event.metadata:
                    raise DeletionCandidateError("stream deletion markers differ from trusted generation")
            if window is not None:
                start, limit, max_bytes = window
                if start <= count < start + limit:
                    retained_bytes += len(_encoded(event))
                    if retained_bytes > max_bytes:
                        raise DeletionCandidateError("requested stream window exceeds its byte budget")
                    retained.append(event)
    if (count != canonical.event_count or tail != canonical.tail_hash
            or tuple(gaps) != canonical.gap_sequences or digest.hexdigest() != expected.sha256):
        raise DeletionCandidateError("stream generation differs from trusted fence")
    # Never expose a selected prefix/window until the complete original byte
    # extent, chain and independent generation have all been verified.
    return tuple(retained)


def _candidate_inventory(root, expected):
    if root.resolve() != root:
        raise DeletionCandidateError("stream candidate root is indirect")
    sid = expected.canonical.session_id
    session = root / sid
    stamps = {root: _file_stamp(root, directory=True),
              session: _file_stamp(session, directory=True)}
    _require_directory_entries(root, {DELETION_CANDIDATE_MANIFEST, sid},
                               "stream candidate has unsupported root entries")
    _require_directory_entries(session, {"complete_history.jsonl"},
                               "stream candidate has unsupported session entries")
    stamps[root / DELETION_CANDIDATE_MANIFEST] = _stamp(
        root / DELETION_CANDIDATE_MANIFEST, _MAX_MANIFEST_BYTES)
    stamps[session / "complete_history.jsonl"] = _stamp(
        session / "complete_history.jsonl", _MAX_STREAM_BYTES)
    return stamps


def _marker(canonical):
    return (stable_json_dumps(canonical.to_payload()) + "\n").encode()


def _admit(root, expected, window=None):
    if not isinstance(expected, StreamingCanonicalDeletionFence):
        raise TypeError("independently trusted streaming deletion fence required")
    root = Path(root).absolute()
    try:
        before = _candidate_inventory(root, expected)
        marker = root / DELETION_CANDIDATE_MANIFEST
        with _closed_stream(marker, _MAX_MANIFEST_BYTES, before[marker]) as (stream, _):
            if stream.read(_MAX_MANIFEST_BYTES + 1) != _marker(expected.canonical):
                raise DeletionCandidateError("stream manifest differs from trusted fence")
        selected = _verify_journal(
            root / expected.canonical.session_id / "complete_history.jsonl", expected, window)
        if before != _candidate_inventory(root, expected):
            raise DeletionCandidateError("stream candidate changed during admission")
        return selected
    except (OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
        raise DeletionCandidateError("stream candidate could not be verified") from exc


def require_streaming_canonical_deletion_candidate(
    root: Path, expected: StreamingCanonicalDeletionFence,
) -> None:
    """Read-only exact admission; no general execution or derivative restore."""
    _admit(root, expected)


def read_streaming_canonical_deletion_window(
    root: Path, expected: StreamingCanonicalDeletionFence, *,
    start_sequence: int = 1, limit: int = 20,
    max_bytes: int = _MAX_WINDOW_BYTES,
) -> tuple[HistoryEvent, ...]:
    """Return only a bounded window after verifying the entire closed stream.

    A corrupted suffix, stale external fence or incomplete inventory refuses
    even an otherwise valid early window. No partial or truncated window is
    returned on overflow; the caller can explicitly request fewer records.
    This is inspection only, never executable history or a complete search.
    """
    if not isinstance(expected, StreamingCanonicalDeletionFence):
        raise TypeError("independently trusted streaming deletion fence required")
    if (type(start_sequence) is not int
            or not 1 <= start_sequence <= expected.canonical.event_count
            or type(limit) is not int or not 1 <= limit <= _MAX_WINDOW_EVENTS
            or type(max_bytes) is not int or not 1 <= max_bytes <= _MAX_WINDOW_BYTES):
        raise ValueError("invalid bounded stream window request")
    return _admit(root, expected, (start_sequence, limit, max_bytes))


def stage_streaming_canonical_deletion_candidate(
    source: Path, destination: Path, *, session_id: str, deletion_id: str,
    dispositions: Sequence[EventDisposition], selected_message_sequences: Sequence[int],
    source_sha256: str,
) -> StreamingCanonicalDeletionFence:
    """Two source passes, one bounded output validation and exclusive publication.

    The first pass collects only bounded reviewed identities and selected text.
    The second checks retained lineage and writes the sanitized generation.
    All source and output records are validated individually. No incomplete
    stage receives a final manifest before the output has been verified.
    The caller retains the returned trusted fence independently.
    """
    validate_storage_identifier(session_id, label="session_id")
    if (not isinstance(deletion_id, str) or _DELETION_ID.fullmatch(deletion_id) is None
            or not isinstance(source_sha256, str) or _HASH.fullmatch(source_sha256) is None):
        raise ValueError("independent source digest and opaque deletion identity required")
    source, dest = Path(source).absolute(), Path(destination).absolute()
    if (dest.parent.resolve() != dest.parent or dest.resolve() != dest
            or deletion_candidate_observed(dest.parent)):
        raise DeletionCandidateError("stream destination is indirect or already quarantined")
    if os.path.lexists(dest):
        raise FileExistsError(dest)
    try:
        stamp, reviewed, retired, retired_ids, changed_hashes, texts, first_selected = _review(
            source, session_id, dispositions, selected_message_sequences, source_sha256)
        dest.mkdir(mode=0o700, exist_ok=False)
        _sync_directory(dest.parent)
        marker = dest / DELETION_CANDIDATE_MANIFEST
        _write_new(marker, [_INCOMPLETE])
        _sync_directory(dest)
        session = dest / session_id
        session.mkdir(mode=0o700)
        _sync_directory(dest)
        temporary = session / ".candidate-history-staging"

        output_digest = hashlib.sha256()
        output_size = 0
        output_tail = None
        output_count = 0
        output_ids = set()

        def chunks():
            nonlocal output_size, output_tail, output_count
            digest = hashlib.sha256()
            with _closed_stream(source, _MAX_STREAM_BYTES, stamp) as (stream, _):
                for event in _events(stream, stamp[4], session_id, allow_gaps=False, digest=digest):
                    seq = event.sequence
                    if seq > len(reviewed) or reviewed[seq - 1].expected_hash != event.hash:
                        raise DeletionCandidateError("source review changed between stream passes")
                    if seq in retired:
                        marker_id = "event_" + hashlib.sha256(
                            f"{deletion_id}:{seq}".encode()).hexdigest()[:32]
                        replacement = replace(event, id=marker_id, type=HISTORY_DELETION_GAP,
                            payload={"deletion_id": deletion_id}, metadata={},
                            prev_hash=output_tail, hash="")
                    else:
                        if event.type in _PROJECTIONS and seq > first_selected:
                            raise DeletionCandidateError("later history projection requires explicit retirement or a reviewed replacement")
                        for value in (event.payload, event.metadata):
                            _check_retained(value, retired=retired, changed_hashes=changed_hashes,
                                            retired_ids=retired_ids, selected_texts=texts)
                        replacement = replace(event, prev_hash=output_tail, hash="")
                    if replacement.id in output_ids:
                        raise DeletionCandidateError("duplicate streamed replacement identity")
                    output_ids.add(replacement.id)
                    replacement.hash = compute_event_hash(replacement)
                    raw = _encoded(replacement)
                    output_size += len(raw)
                    if len(raw) > _MAX_RECORD_BYTES or output_size > _MAX_STREAM_BYTES:
                        raise DeletionCandidateError("sanitized stream exceeds supported extent")
                    output_digest.update(raw)
                    output_tail = replacement.hash
                    output_count = seq
                    yield raw
            if (output_count != len(reviewed) or digest.hexdigest() != source_sha256
                    or deletion_candidate_observed(source.parent)):
                raise DeletionCandidateError("source changed between stream passes")

        _write_new(temporary, chunks())
        canonical = CanonicalDeletionFence(session_id, deletion_id, output_count,
                                           tuple(sorted(retired)), output_tail)
        expected = StreamingCanonicalDeletionFence(canonical, output_size, output_digest.hexdigest())
        # Validate before exposing a complete manifest; a crash before this
        # point leaves only an incomplete quarantined staging root.
        _verify_journal(temporary, expected)
        if _stamp(source, _MAX_STREAM_BYTES) != stamp:
            raise DeletionCandidateError("source changed before stream publication")
        final = session / "complete_history.jsonl"
        os.link(temporary, final, follow_symlinks=False)
        _sync_directory(session)
        temporary.unlink()
        _sync_directory(session)
        manifest_stage = dest / ".candidate-manifest-staging"
        _write_new(manifest_stage, [_marker(canonical)])
        os.replace(manifest_stage, marker)
        _sync_directory(dest)
        require_streaming_canonical_deletion_candidate(dest, expected)
        if (_stamp(source, _MAX_STREAM_BYTES) != stamp
                or deletion_candidate_observed(source.parent)):
            raise DeletionCandidateError("source changed during stream publication")
        return expected
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError) as exc:
        raise DeletionCandidateError("streaming deletion candidate could not be staged") from exc
