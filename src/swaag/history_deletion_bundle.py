"""One reviewed, closed single-session generation and a paired quarantine.

This binds the existing composite and v2 execution artifacts to one exact
canonical generation and checks their known retired lineage across stores.
It neither deletes the original nor makes the sanitized state executable.
Unsupported stores, other sessions, later generations and external copies
remain outside the supported review. The caller must independently quiesce
writers and retain the returned fence; no caller hash grants authority.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Sequence

from swaag.events import DELETION_CANDIDATE_MANIFEST
from swaag.history_deletion_admission import (
    CompositeDeletionError, CompositeDeletionFence, _file_stamp,
    _require_directory_entries, _exact_database_digest, _snapshot_tree,
)
from swaag.history_deletion_candidate import (
    EventDisposition, _MAX_MANIFEST_BYTES, _sync_directory, _write_new,
    verify_canonical_deletion_candidate,
)
from swaag.history_deletion_execution import (
    ExecutionProjectionFence, ExecutionRowReview, _projection_bytes,
    _projection_stamps, _read_verified_execution_projection,
    _validate_projection_shape, stage_execution_projection,
)
from swaag.history_deletion_review import (
    ReceiptDisposition, ProjectionDisposition, EmbeddingSourceReview,
    ArchiveSourceReview, _compile_reviewed,
)
from swaag.history_deletion_seal import (
    SealedCompositeDeletionFence, stage_sealed_composite_deletion_candidate,
    require_sealed_composite_deletion_candidate,
)
from swaag.types import HistoryEvent
from swaag.utils import stable_json_dumps


def compile_reviewed_integrated_deletion(
    original_snapshot: Path, *, session_id: str, deletion_id: str,
    event_dispositions: Sequence[EventDisposition],
    selected_message_sequences: Sequence[int],
    control_dispositions: Sequence[ReceiptDisposition],
    operation_dispositions: Sequence[ReceiptDisposition],
    projection_dispositions: Sequence[ProjectionDisposition],
    execution_row_dispositions: Sequence[ExecutionRowReview],
    embedding_review: EmbeddingSourceReview | None = None,
    archive_review: ArchiveSourceReview | None = None,
):
    """Explicit integrated review; no automatic inference of dispositions."""
    if projection_dispositions is None or execution_row_dispositions is None:
        raise TypeError("complete original projection and execution reviews required")
    return _compile_reviewed(
        original_snapshot,session_id=session_id,deletion_id=deletion_id,
        event_dispositions=event_dispositions,
        selected_message_sequences=selected_message_sequences,
        control_dispositions=control_dispositions,
        operation_dispositions=operation_dispositions,allow_retention=True,
        projection_dispositions=projection_dispositions,
        embedding_review=embedding_review,archive_review=archive_review,
        execution_row_dispositions=execution_row_dispositions,
    )


@dataclass(frozen=True, slots=True)
class IntegratedDeletionFence:
    composite: SealedCompositeDeletionFence
    execution: ExecutionProjectionFence

    def __post_init__(self):
        if (not isinstance(self.composite,SealedCompositeDeletionFence)
                or not isinstance(self.execution,ExecutionProjectionFence)
                or self.composite.composite.canonical!=self.execution.canonical):
            raise ValueError("integrated deletion fences have different canonical generations")

    def to_payload(self):
        return {"version":1,"composite":self.composite.to_payload(),
                "execution":self.execution.to_payload()}

    @classmethod
    def from_payload(cls,payload):
        if (not isinstance(payload,dict) or set(payload)!={"version","composite","execution"}
                or type(payload["version"]) is not int or payload["version"]!=1):
            raise ValueError("invalid integrated deletion fence")
        return cls(SealedCompositeDeletionFence.from_payload(payload["composite"]),
                   ExecutionProjectionFence.from_payload(payload["execution"]))


def _require_integrated_scope(projection):
    if projection["version"]!=2 or projection["other_journals"]!=[]:
        raise CompositeDeletionError("integrated deletion requires complete v2 single-session execution review")


def _marker(canonical):
    return (stable_json_dumps(canonical.to_payload())+"\n").encode()


def stage_integrated_deletion_candidate(
    destination: Path, events: Sequence[HistoryEvent], composite: CompositeDeletionFence,
    projection: dict, execution: ExecutionProjectionFence, *,
    retained_controls: Sequence[dict] = (), retained_operations: Sequence[dict] = (),
) -> IntegratedDeletionFence:
    """Stage two independently verifiable child artifacts beneath a quarantine marker.

    Only reviewed, sanitized inputs belong here. Do not mix in-place or
    activate the child stores. Incomplete staging is retained and refused.
    """
    if not isinstance(composite,CompositeDeletionFence) or not isinstance(execution,ExecutionProjectionFence):
        raise TypeError("independently reviewed composite and execution fences required")
    if composite.canonical!=execution.canonical:
        raise CompositeDeletionError("integrated deletion generations differ")
    verify_canonical_deletion_candidate(events,composite.canonical)
    try:
        _validate_projection_shape(projection,execution)
        _require_integrated_scope(projection)
        if hashlib.sha256(_projection_bytes(projection)).hexdigest()!=execution.projection_sha256:
            raise CompositeDeletionError("integrated execution projection differs from its fence")
    except (ValueError,TypeError,KeyError,RecursionError) as exc:
        raise CompositeDeletionError("integrated execution projection is unverified") from None
    root=Path(destination).absolute()
    if root.parent.resolve()!=root.parent:
        raise CompositeDeletionError("integrated deletion parent is indirect")
    root.mkdir(mode=0o700,exist_ok=False)
    _sync_directory(root.parent)
    _write_new(root/DELETION_CANDIDATE_MANIFEST,[_marker(composite.canonical)])
    _sync_directory(root)
    sealed=stage_sealed_composite_deletion_candidate(
        root/"history",events,composite,retained_controls=retained_controls,
        retained_operations=retained_operations)
    stage_execution_projection(root/"execution",events,projection,execution)
    _sync_directory(root)
    fence=IntegratedDeletionFence(sealed,execution)
    require_integrated_deletion_candidate(root,fence)
    return fence


def _stamps(root,expected):
    if root.resolve()!=root:
        raise CompositeDeletionError("integrated deletion root is indirect")
    result={root:_file_stamp(root,directory=True)}
    _require_directory_entries(root,{DELETION_CANDIDATE_MANIFEST,"history","execution"},
                               "integrated deletion inventory is incomplete or unsupported")
    marker=root/DELETION_CANDIDATE_MANIFEST
    result[marker]=_file_stamp(marker,directory=False,max_bytes=_MAX_MANIFEST_BYTES)
    result.update(_snapshot_tree(root/"history",expected.composite.composite))
    result.update(_projection_stamps(root/"execution",expected.execution))
    return result


def require_integrated_deletion_candidate(root: Path, expected: IntegratedDeletionFence):
    """Verify exact trusted paired artifacts read-only, not a live restore."""
    if not isinstance(expected,IntegratedDeletionFence):
        raise TypeError("independently trusted integrated deletion fence required")
    root=Path(root).absolute()
    try:
        before=_stamps(root,expected)
        marker=root/DELETION_CANDIDATE_MANIFEST
        if _exact_database_digest(marker,before[marker])!=hashlib.sha256(
                _marker(expected.execution.canonical)).hexdigest():
            raise CompositeDeletionError("integrated quarantine marker differs")
        require_sealed_composite_deletion_candidate(root/"history",expected.composite)
        projection=_read_verified_execution_projection(root/"execution",expected.execution)
        _require_integrated_scope(projection)
        if before!=_stamps(root,expected):
            raise CompositeDeletionError("integrated deletion bundle changed during verification")
    except (OSError,ValueError,TypeError,KeyError,RecursionError) as exc:
        raise CompositeDeletionError("integrated deletion bundle is unverified") from None
