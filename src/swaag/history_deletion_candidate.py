"""Offline compilation of a reviewed, read-only canonical deletion candidate.

No operation in this module deletes or replaces the authoritative source,
admits execution, authorizes deletion, certifies semantic closure or restores a
session. A trusted operator must review exact event dispositions and all other
controlled stores separately. The current bounded implementation is for staged
qualification, not arbitrarily large live journals.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Sequence

from swaag.events import (
    DELETION_CANDIDATE_MANIFEST, HISTORY_DELETION_GAP, EventSchemaError,
    compute_event_hash, verify_event_integrity,
)
from swaag.types import HistoryEvent
from swaag.utils import stable_json_dumps, validate_storage_identifier


_MAX_EVENTS = 20_000
_MAX_BYTES = 64 * 1024 * 1024
_MAX_MANIFEST_BYTES = 512 * 1024
_HASH = re.compile(r"[0-9a-f]{64}")
_DELETION_ID = re.compile(r"deletion_[0-9a-f]{32}")
_EVENT_ID = re.compile(r"event_[0-9a-f]{12,64}")
_HASH_IN_TEXT = re.compile(r"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])")
_EVENT_ID_IN_TEXT = re.compile(r"event_[0-9a-f]{12,64}(?![0-9a-f])")
_PROJECTIONS = frozenset({
    "summary_created", "history_compacted", "history_compressed", "history_reprojected",
})
_SEQUENCE_KEYS = frozenset({
    "source_sequence", "source_event_sequence", "source_message_event_sequence",
    "projection_event_sequence", "selection_source_event_sequence",
    "source_message_sequence", "turn_started_sequence",
})
_SEQUENCE_LIST_KEYS = frozenset({
    "source_sequences", "source_event_sequences", "verbatim_repetition_sequences",
})


class DeletionCandidateError(RuntimeError):
    """The bounded offline candidate is incomplete or cannot be verified."""


@dataclass(frozen=True, slots=True)
class EventDisposition:
    sequence: int
    expected_hash: str
    retire: bool

    def __post_init__(self):
        if (type(self.sequence) is not int or self.sequence <= 0
                or not isinstance(self.expected_hash, str)
                or _HASH.fullmatch(self.expected_hash) is None
                or type(self.retire) is not bool):
            raise ValueError("invalid exact event disposition")


@dataclass(frozen=True, slots=True)
class CanonicalDeletionFence:
    session_id: str
    deletion_id: str
    event_count: int
    gap_sequences: tuple[int, ...]
    tail_hash: str

    def __post_init__(self):
        validate_storage_identifier(self.session_id, label="session_id")
        if (not isinstance(self.deletion_id, str)
                or _DELETION_ID.fullmatch(self.deletion_id) is None
                or type(self.event_count) is not int
                or not 1 < self.event_count <= _MAX_EVENTS
                or type(self.gap_sequences) is not tuple
                or not self.gap_sequences
                or any(type(seq) is not int or not 1 < seq <= self.event_count
                       for seq in self.gap_sequences)
                or tuple(sorted(set(self.gap_sequences))) != self.gap_sequences
                or not isinstance(self.tail_hash, str)
                or _HASH.fullmatch(self.tail_hash) is None):
            raise ValueError("invalid canonical deletion fence")

    def to_payload(self) -> dict[str, Any]:
        return {"version": 1, "session_id": self.session_id,
                "deletion_id": self.deletion_id, "event_count": self.event_count,
                "gap_sequences": list(self.gap_sequences), "tail_hash": self.tail_hash}

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> CanonicalDeletionFence:
        if (not isinstance(payload, dict)
                or set(payload) != {"version", "session_id", "deletion_id",
                                    "event_count", "gap_sequences", "tail_hash"}
                or type(payload["version"]) is not int or payload["version"] != 1
                or not isinstance(payload["gap_sequences"], list)):
            raise ValueError("invalid canonical deletion manifest")
        return cls(payload["session_id"], payload["deletion_id"], payload["event_count"],
                   tuple(payload["gap_sequences"]), payload["tail_hash"])


def _encoded(event: HistoryEvent) -> bytes:
    return (stable_json_dumps(asdict(event)) + "\n").encode("utf-8")


def _verified_events(events: Sequence[HistoryEvent], session_id: str) -> None:
    if not 0 < len(events) <= _MAX_EVENTS:
        raise DeletionCandidateError("candidate event count is outside the supported bound")
    validate_storage_identifier(session_id, label="session_id")
    previous = None
    ids: set[str] = set()
    total = 0
    for sequence, event in enumerate(events, 1):
        if (not isinstance(event, HistoryEvent) or event.session_id != session_id
                or type(event.sequence) is not int or event.sequence != sequence
                or type(event.version) is not int
                or not isinstance(event.id, str) or _EVENT_ID.fullmatch(event.id) is None
                or event.id in ids):
            raise DeletionCandidateError("source event identity is mixed, missing or invalid")
        try:
            stamp = datetime.fromisoformat(event.timestamp)
            if stamp.utcoffset() is None:
                raise ValueError("timestamp has no offset")
            verify_event_integrity(event, previous)
            total += len(_encoded(event))
        except (EventSchemaError, TypeError, ValueError, OverflowError) as exc:
            raise DeletionCandidateError("source event integrity is unverified") from None
        if total > _MAX_BYTES:
            raise DeletionCandidateError("candidate source exceeds the supported byte bound")
        if ((sequence == 1) != (event.event_type == "session_created")
                or (sequence == 1 and event.payload.get("session_id") != session_id)):
            raise DeletionCandidateError("source session creation identity is invalid")
        ids.add(event.id)
        previous = event.hash


def _check_retained(value: Any, *, retired: set[int], changed_hashes: set[str],
                    retired_ids: set[str], selected_texts: tuple[str, ...]) -> None:
    """Reject recognized stale lineage; never infer semantic deletion closure."""
    if isinstance(value, str):
        if (any(m.group() in changed_hashes for m in _HASH_IN_TEXT.finditer(value))
                or any(m.group() in retired_ids for m in _EVENT_ID_IN_TEXT.finditer(value))):
            raise DeletionCandidateError("retained event references an erased or superseded source identity")
        if any(value == text or (len(text) >= 16 and text in value) for text in selected_texts):
            raise DeletionCandidateError("retained event contains exact selected message text")
    elif isinstance(value, list):
        for item in value:
            _check_retained(item, retired=retired, changed_hashes=changed_hashes,
                            retired_ids=retired_ids, selected_texts=selected_texts)
    elif isinstance(value, dict):
        for key in _SEQUENCE_KEYS:
            seq = value.get(key)
            if type(seq) is int and seq in retired:
                raise DeletionCandidateError("retained event refers to a retired source sequence")
        for key in _SEQUENCE_LIST_KEYS:
            seqs = value.get(key)
            if isinstance(seqs, list) and any(type(seq) is int and seq in retired for seq in seqs):
                raise DeletionCandidateError("retained event refers to retired source sequences")
        seq = value.get("sequence")
        if ("session_id" in value or "relationship" in value) and type(seq) is int and seq in retired:
            raise DeletionCandidateError("retained event contains a retired structured source reference")
        for start_key, end_key in (
                ("start_sequence", "end_sequence"),
                ("source_event_start_sequence", "source_event_end_sequence")):
            start, end = value.get(start_key), value.get(end_key)
            if (type(start) is int and type(end) is int
                    and any(start <= seq <= end for seq in retired)):
                raise DeletionCandidateError("retained event contains a range covering a retired source")
        for key, item in value.items():
            _check_retained(key, retired=retired, changed_hashes=changed_hashes,
                            retired_ids=retired_ids, selected_texts=selected_texts)
            _check_retained(item, retired=retired, changed_hashes=changed_hashes,
                            retired_ids=retired_ids, selected_texts=selected_texts)


def compile_canonical_deletion_candidate(
    events: Sequence[HistoryEvent], *, session_id: str, deletion_id: str,
    dispositions: Sequence[EventDisposition], selected_message_sequences: Sequence[int],
) -> tuple[tuple[HistoryEvent, ...], CanonicalDeletionFence]:
    """Compile one exact externally reviewed generation, without changing its source.

    Every original event (including those before the selected message) needs an
    exact hash-bound disposition. Retention of recognized stale references and
    exact selected text fails closed. This is intentionally conservative about
    cross-session references and summaries. The caller, not this function,
    must establish actual authorization and complete semantic/cross-store
    dependency coverage. No result may be activated as a writable history.
    """
    if not isinstance(deletion_id, str) or _DELETION_ID.fullmatch(deletion_id) is None:
        raise ValueError("invalid opaque deletion identity")
    _verified_events(events, session_id)
    if any(event.event_type == HISTORY_DELETION_GAP for event in events):
        raise DeletionCandidateError("multiple deletion generations are not yet supported")
    if len(dispositions) != len(events):
        raise DeletionCandidateError("every source event requires an exact reviewed disposition")
    for event, disposition in zip(events, dispositions):
        if (not isinstance(disposition, EventDisposition)
                or disposition.sequence != event.sequence or disposition.expected_hash != event.hash):
            raise DeletionCandidateError("reviewed event disposition is stale or out of order")
    retired = {item.sequence for item in dispositions if item.retire}
    if (1 in retired or not selected_message_sequences
            or any(type(seq) is not int or seq not in retired for seq in selected_message_sequences)
            or len(set(selected_message_sequences)) != len(selected_message_sequences)):
        raise DeletionCandidateError("selected messages must be exactly retired; session creation must survive")
    selected = set(selected_message_sequences)
    texts = []
    for seq in sorted(selected):
        event = events[seq - 1]
        message = event.payload.get("message")
        if (event.event_type != "message_added" or not isinstance(message, dict)
                or message.get("role") not in {"user", "assistant"}
                or not isinstance(message.get("content"), str)
                or not message["content"]
                or not isinstance(message.get("metadata", {}), dict)
                or message.get("metadata", {}).get("internal_action") is True):
            raise DeletionCandidateError("selection is not a visible original message")
        texts.append(message["content"])
    for seq in retired - selected:
        event = events[seq - 1]
        message = event.payload.get("message")
        if (event.event_type == "message_added" and isinstance(message, dict)
                and message.get("role") in {"user", "assistant"}
                and not (isinstance(message.get("metadata"), dict)
                         and message["metadata"].get("internal_action") is True)):
            raise DeletionCandidateError(
                "retiring another visible message requires its explicit selection")
    first_change = min(retired)
    changed_hashes = {event.hash for event in events[first_change - 1:]}
    # Exact selected-text digests must not survive as indirect content
    # commitments (especially for short, guessable messages).
    changed_hashes.update(hashlib.sha256(text.encode("utf-8")).hexdigest()
                          for text in texts)
    retired_ids = {events[seq - 1].id for seq in retired}
    result = []
    previous = None
    for event in events:
        if event.sequence in retired:
            # Marker identity is derived only from opaque deletion identity and
            # sequence, never from deleted content or its original digest.
            marker_id = "event_" + hashlib.sha256(
                f"{deletion_id}:{event.sequence}".encode()).hexdigest()[:32]
            replacement = replace(event, id=marker_id, type=HISTORY_DELETION_GAP,
                                  payload={"deletion_id": deletion_id}, metadata={},
                                  prev_hash=previous, hash="")
        else:
            if event.event_type in _PROJECTIONS and event.sequence > min(selected):
                raise DeletionCandidateError("later history projection requires explicit retirement or a reviewed replacement")
            _check_retained(event.payload, retired=retired, changed_hashes=changed_hashes,
                            retired_ids=retired_ids, selected_texts=tuple(texts))
            _check_retained(event.metadata, retired=retired, changed_hashes=changed_hashes,
                            retired_ids=retired_ids, selected_texts=tuple(texts))
            # Deep copy the JSON values so mutable caller state cannot alter
            # the candidate or retained source through a shared object.
            replacement = replace(event, payload=json.loads(stable_json_dumps(event.payload)),
                                  metadata=json.loads(stable_json_dumps(event.metadata)),
                                  prev_hash=previous, hash="")
        replacement.hash = compute_event_hash(replacement)
        result.append(replacement)
        previous = replacement.hash
    fence = CanonicalDeletionFence(session_id, deletion_id, len(result),
                                   tuple(sorted(retired)), result[-1].hash)
    verify_canonical_deletion_candidate(result, fence)
    return tuple(result), fence


def verify_canonical_deletion_candidate(
    events: Sequence[HistoryEvent], expected: CanonicalDeletionFence,
) -> None:
    if not isinstance(expected, CanonicalDeletionFence):
        raise TypeError("independently trusted canonical deletion fence required")
    _verified_events(events, expected.session_id)
    if len(events) != expected.event_count or events[-1].hash != expected.tail_hash:
        raise DeletionCandidateError("candidate generation does not match the trusted fence")
    gaps = tuple(event.sequence for event in events if event.event_type == HISTORY_DELETION_GAP)
    if gaps != expected.gap_sequences or any(
            events[seq - 1].payload != {"deletion_id": expected.deletion_id} for seq in gaps):
        raise DeletionCandidateError("candidate deletion markers do not match the trusted fence")


def _sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_new(path: Path, chunks) -> None:
    with path.open("xb") as stream:
        os.chmod(path, 0o600)
        for chunk in chunks:
            stream.write(chunk)
        stream.flush()
        os.fsync(stream.fileno())


def stage_canonical_deletion_candidate(
    destination: Path, events: Sequence[HistoryEvent], expected: CanonicalDeletionFence,
) -> None:
    """Write a new quarantined root; never replace an existing root or journal.

    The marker is durable before the canonical journal becomes visible. A
    failed stage is retained for diagnosis and cannot be admitted as complete.
    The trusted fence must also be retained independently by the caller.
    """
    verify_canonical_deletion_candidate(events, expected)
    destination = Path(destination)
    destination.mkdir(mode=0o700, exist_ok=False)
    _sync_directory(destination.parent)
    _write_new(destination / DELETION_CANDIDATE_MANIFEST,
               [(stable_json_dumps(expected.to_payload()) + "\n").encode()])
    _sync_directory(destination)
    session = destination / expected.session_id
    session.mkdir(mode=0o700)
    _sync_directory(destination)
    temporary = session / ".candidate-history-staging"
    _write_new(temporary, (_encoded(event) for event in events))
    # A hard link publishes without overwriting even an unexpected target.
    os.link(temporary, session / "complete_history.jsonl", follow_symlinks=False)
    _sync_directory(session)
    temporary.unlink()
    _sync_directory(session)
    require_canonical_deletion_candidate(destination, expected)


def read_local_candidate_fence(root: Path) -> CanonicalDeletionFence:
    """Read an untrusted staging manifest, never independent restore authority."""
    root = Path(root)
    manifest = root / DELETION_CANDIDATE_MANIFEST
    if root.is_symlink() or manifest.is_symlink() or not manifest.is_file():
        raise DeletionCandidateError("staged generation manifest is unavailable or unsafe")
    try:
        # The format has at most one small integer per bounded event plus
        # fixed metadata. Limit malformed manifests before allocating JSON.
        with manifest.open("rb") as stream:
            raw = stream.read(_MAX_MANIFEST_BYTES + 1)
        if len(raw) > _MAX_MANIFEST_BYTES:
            raise DeletionCandidateError("staged manifest exceeds the supported bound")
        fence = CanonicalDeletionFence.from_payload(json.loads(raw))
        if raw != (stable_json_dumps(fence.to_payload()) + "\n").encode():
            raise DeletionCandidateError("staged manifest is not the exact canonical encoding")
        return fence
    except (OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
        raise DeletionCandidateError("staged generation manifest could not be verified") from None


def require_canonical_deletion_candidate(
    root: Path, expected: CanonicalDeletionFence,
) -> None:
    """Read-only admission of the staged artifact against an independent fence."""
    _read_verified_candidate_events(root, expected)


def _read_verified_candidate_events(
    root: Path, expected: CanonicalDeletionFence,
) -> tuple[HistoryEvent, ...]:
    """Return exact verified canonical events for bounded offline admission."""

    if not isinstance(expected, CanonicalDeletionFence):
        raise TypeError("independently trusted canonical deletion fence required")
    root = Path(root)
    manifest = root / DELETION_CANDIDATE_MANIFEST
    session = root / expected.session_id
    source = session / "complete_history.jsonl"
    if (root.is_symlink() or session.is_symlink() or manifest.is_symlink()
            or source.is_symlink() or not manifest.is_file() or not source.is_file()
            or (session / ".candidate-history-staging").exists()
            or (session / ".candidate-history-staging").is_symlink()):
        raise DeletionCandidateError("staged generation is incomplete or has unsafe paths")
    try:
        if source.stat().st_size > _MAX_BYTES:
            raise DeletionCandidateError("staged generation exceeds the supported bound")
        actual = read_local_candidate_fence(root)
        if actual != expected:
            raise DeletionCandidateError("candidate manifest differs from the trusted fence")
        events = []
        total = 0
        with source.open("rb") as stream:
            while line := stream.readline(_MAX_BYTES - total + 1):
                total += len(line)
                if total > _MAX_BYTES or len(events) >= _MAX_EVENTS:
                    raise DeletionCandidateError("staged generation exceeds the supported bound")
                event = HistoryEvent(**json.loads(line))
                # A decoded dictionary/hash alone cannot detect discarded
                # duplicate JSON keys that retain deleted raw bytes.
                if line != _encoded(event):
                    raise DeletionCandidateError("staged event is not the exact canonical encoding")
                events.append(event)
        verify_canonical_deletion_candidate(events, expected)
        return tuple(events)
    except (OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
        raise DeletionCandidateError("staged generation could not be verified") from None
