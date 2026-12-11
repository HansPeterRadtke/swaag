"""Exact-byte commitments for a newly constructed quarantined deletion bundle.

A logical row/schema check does not exclude old payload bytes in SQLite free
pages. This separate admission contract binds all five freshly constructed
files to an independently retained trusted commitment. It never seals an
arbitrary existing snapshot, deletes a source, activates a candidate, or
asserts physical erasure, authorization, semantic closure or manifest freshness.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Sequence

from swaag.events import DELETION_CANDIDATE_MANIFEST
from swaag.history_deletion_admission import (
    CompositeDeletionError, CompositeDeletionFence, _MAX_DB_BYTES, _STORES,
    _exact_database_digest, _snapshot_tree, require_composite_deletion_candidate,
    stage_composite_deletion_candidate,
)
from swaag.history_deletion_candidate import _MAX_BYTES, _MAX_MANIFEST_BYTES
from swaag.types import HistoryEvent

_HASH = re.compile(r"[0-9a-f]{64}")


def _paths(fence: CompositeDeletionFence) -> dict[str, int]:
    return {
        DELETION_CANDIDATE_MANIFEST: _MAX_MANIFEST_BYTES,
        f"{fence.canonical.session_id}/complete_history.jsonl": _MAX_BYTES,
        **{name: _MAX_DB_BYTES for name in _STORES},
    }


@dataclass(frozen=True, slots=True)
class CandidateFileCommitment:
    relative_path: str
    byte_count: int
    sha256: str

    def __post_init__(self):
        if (not isinstance(self.relative_path, str)
                or not self.relative_path or len(self.relative_path) > 512
                or type(self.byte_count) is not int
                or not 1 <= self.byte_count <= _MAX_DB_BYTES
                or not isinstance(self.sha256, str)
                or _HASH.fullmatch(self.sha256) is None):
            raise ValueError("invalid candidate file commitment")

    def to_payload(self) -> dict[str, Any]:
        return {"relative_path": self.relative_path,
                "byte_count": self.byte_count, "sha256": self.sha256}

    @classmethod
    def from_payload(cls, payload):
        if (not isinstance(payload, dict)
                or set(payload) != {"relative_path", "byte_count", "sha256"}):
            raise ValueError("invalid candidate file commitment")
        return cls(**payload)


@dataclass(frozen=True, slots=True)
class SealedCompositeDeletionFence:
    """Trusted logical fence plus complete exact fresh-generation file bytes.

    The caller must retain this outside the candidate, independently of any
    old backup that may be presented for restore. A caller-supplied digest is
    not proof of authorization or that the caller actually used fresh staging.
    """
    composite: CompositeDeletionFence
    files: tuple[CandidateFileCommitment, ...]

    def __post_init__(self):
        if not isinstance(self.composite, CompositeDeletionFence):
            raise ValueError("independent composite deletion fence required")
        expected = _paths(self.composite)
        if (type(self.files) is not tuple or len(self.files) != len(expected)
                or any(not isinstance(item, CandidateFileCommitment)
                       for item in self.files)):
            raise ValueError("complete sealed file inventory required")
        names = {item.relative_path for item in self.files}
        if (names != set(expected) or len(names) != len(self.files)
                or any(item.byte_count > expected[item.relative_path]
                       for item in self.files)):
            raise ValueError("sealed file inventory differs from the supported bundle")
        object.__setattr__(self, "files", tuple(sorted(
            self.files, key=lambda item: item.relative_path)))

    def to_payload(self) -> dict[str, Any]:
        return {"version": 1, "composite": self.composite.to_payload(),
                "files": [item.to_payload() for item in self.files]}

    @classmethod
    def from_payload(cls, payload):
        if (not isinstance(payload, dict)
                or set(payload) != {"version", "composite", "files"}
                or type(payload["version"]) is not int or payload["version"] != 1
                or not isinstance(payload["files"], list)
                or len(payload["files"]) != 5):
            raise ValueError("invalid sealed deletion fence")
        return cls(CompositeDeletionFence.from_payload(payload["composite"]),
                   tuple(CandidateFileCommitment.from_payload(item)
                         for item in payload["files"]))


def _file_commitments(root: Path, expected: CompositeDeletionFence, stamps):
    # The complete private tree was already inventoried. All supported files
    # are bounded by _snapshot_tree; stream through the existing direct,
    # single-link file digest primitive (including descriptor identity checks).
    return tuple(CandidateFileCommitment(name, stamps[root / name][3],
                                        _exact_database_digest(root / name, stamps[root / name]))
                 for name in sorted(_paths(expected)))


def stage_sealed_composite_deletion_candidate(
    destination: Path, events: Sequence[HistoryEvent], expected: CompositeDeletionFence,
    *, retained_controls: Sequence[dict] = (), retained_operations: Sequence[dict] = (),
) -> SealedCompositeDeletionFence:
    """Build fresh sanitized stores exclusively and return their external seal.

    Never accept a pre-existing root as a source of seal authority. Preserve
    any failed stage in quarantine. The caller must independently retain the
    returned commitment before any later copy/admission is considered.
    """
    if not isinstance(expected, CompositeDeletionFence):
        raise TypeError("independently reviewed composite deletion fence required")
    root = Path(destination).absolute()
    stage_composite_deletion_candidate(
        root, events, expected, retained_controls=retained_controls,
        retained_operations=retained_operations)
    try:
        before = _snapshot_tree(root, expected)
        files = _file_commitments(root, expected, before)
        if before != _snapshot_tree(root, expected):
            raise CompositeDeletionError("fresh sealed candidate changed during review")
        sealed = SealedCompositeDeletionFence(expected, files)
        require_sealed_composite_deletion_candidate(root, sealed)
        return sealed
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise CompositeDeletionError("fresh candidate byte commitments are unverified") from None


def require_sealed_composite_deletion_candidate(
    root: Path, expected: SealedCompositeDeletionFence,
) -> None:
    """Verify exact staged bytes AND existing logical constraints, read-only.

    This is stricter than logical-only admission: even a semantically
    equivalent SQLite rewrite needs a separately qualified fresh generation,
    never a newly captured commitment to the suspect copy. Concurrent
    adversarial writes and promotion/restore execution are not supported.
    """
    if not isinstance(expected, SealedCompositeDeletionFence):
        raise TypeError("independently trusted sealed deletion fence required")
    root = Path(root).absolute()
    try:
        before = _snapshot_tree(root, expected.composite)
        if _file_commitments(root, expected.composite, before) != expected.files:
            raise CompositeDeletionError("candidate bytes differ from trusted fresh generation")
        require_composite_deletion_candidate(root, expected.composite)
        if before != _snapshot_tree(root, expected.composite):
            raise CompositeDeletionError("sealed candidate changed during verification")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise CompositeDeletionError("sealed candidate could not be verified") from None
