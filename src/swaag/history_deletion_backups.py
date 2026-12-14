"""Reviewed current-generation backup admission and quarantined copy recovery.

The caller supplies the independently retained current deletion fence and the
exact inventory of a closed, private backup directory. This bounded operation
does not discover all controlled backups, certify their deletion, confer
authorization or make the recovered artifact executable. Sources are
read-only and quiescent; there is no stale-copy fallback or in-place repair.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import stat

from swaag.events import DELETION_CANDIDATE_MANIFEST
from swaag.history_deletion_admission import (
    CompositeDeletionError, _file_stamp, _require_directory_entries,
)
from swaag.history_deletion_bundle import (
    IntegratedDeletionFence, _marker, _stamps,
    require_integrated_deletion_candidate,
)
from swaag.history_deletion_candidate import _sync_directory, _write_new
from swaag.utils import validate_storage_identifier


_MAX_COPIES = 16


@dataclass(frozen=True, slots=True)
class IntegratedBackupSetFence:
    """Independent exact direct-child inventory of one current generation."""

    current: IntegratedDeletionFence
    copy_ids: tuple[str, ...]

    def __post_init__(self):
        if (not isinstance(self.current, IntegratedDeletionFence)
                or type(self.copy_ids) is not tuple
                or not 1 <= len(self.copy_ids) <= _MAX_COPIES):
            raise ValueError("bounded independently reviewed backup inventory required")
        names = tuple(validate_storage_identifier(name, label="backup copy")
                      for name in self.copy_ids)
        if len(set(names)) != len(names):
            raise ValueError("duplicate backup copy identity")
        object.__setattr__(self, "copy_ids", tuple(sorted(names)))

    def to_payload(self):
        return {"version": 1, "current": self.current.to_payload(),
                "copy_ids": list(self.copy_ids)}

    @classmethod
    def from_payload(cls, payload):
        if (not isinstance(payload, dict)
                or set(payload) != {"version", "current", "copy_ids"}
                or type(payload["version"]) is not int or payload["version"] != 1
                or not isinstance(payload["copy_ids"], list)
                or not 1 <= len(payload["copy_ids"]) <= _MAX_COPIES):
            raise ValueError("invalid reviewed backup inventory")
        return cls(IntegratedDeletionFence.from_payload(payload["current"]),
                   tuple(payload["copy_ids"]))


def _backup_stamps(root: Path, expected: IntegratedBackupSetFence):
    if root.resolve() != root:
        raise CompositeDeletionError("backup set root is indirect")
    result = {root: _file_stamp(root, directory=True)}
    _require_directory_entries(
        root, set(expected.copy_ids),
        "backup inventory contains missing or unreviewed copies",
    )
    for name in expected.copy_ids:
        result.update(_stamps(root / name, expected.current))
    # Separate reviewed copies must actually occupy distinct storage entries;
    # neither directory aliases nor multiple names for one inode count twice.
    identities = {(stamp[0], stamp[1]) for stamp in result.values()}
    if len(identities) != len(result):
        raise CompositeDeletionError("backup inventory contains aliased storage")
    return result


def _review_backup_set(root: Path, expected: IntegratedBackupSetFence):
    if not isinstance(expected, IntegratedBackupSetFence):
        raise TypeError("independently trusted current backup inventory required")
    before = _backup_stamps(root, expected)
    for name in expected.copy_ids:
        require_integrated_deletion_candidate(root / name, expected.current)
    if before != _backup_stamps(root, expected):
        raise CompositeDeletionError("backup set changed during verification")
    return before


def require_integrated_backup_set(root: Path, expected: IntegratedBackupSetFence) -> None:
    """Verify every declared copy against the same external current fence.

    Refuse missing, mixed, stale, extra or changing copies even if one
    individually selected copy is valid. The scope is the supplied closed
    directory, not every backup that may exist elsewhere.
    """
    try:
        _review_backup_set(Path(root).absolute(), expected)
    except OSError as exc:
        raise CompositeDeletionError("backup set is unverified") from exc


def _copy_reviewed_file(source: Path, target: Path, expected_stamp):
    size = expected_stamp[3]
    if _file_stamp(source, directory=False, max_bytes=size) != expected_stamp:
        raise CompositeDeletionError("backup file changed before copying")
    fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        def identity():
            st = os.fstat(stream.fileno())
            if (not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid()
                    or st.st_mode & 0o077 or st.st_nlink != 1):
                raise CompositeDeletionError("unsafe backup file")
            return (st.st_dev, st.st_ino, st.st_mode, st.st_size,
                    st.st_mtime_ns, st.st_ctime_ns)

        def chunks():
            if identity() != expected_stamp:
                raise CompositeDeletionError("backup file changed during open")
            remaining = size
            while remaining:
                chunk = stream.read(min(1024 * 1024, remaining))
                if not chunk:
                    raise CompositeDeletionError("backup file truncated during copying")
                remaining -= len(chunk)
                yield chunk
            if stream.read(1) or identity() != expected_stamp:
                raise CompositeDeletionError("backup file changed during copying")

        _write_new(target, chunks())
    if _file_stamp(source, directory=False, max_bytes=size) != expected_stamp:
        raise CompositeDeletionError("backup file changed after copying")


def stage_integrated_backup_restore(
    root: Path, copy_id: str, destination: Path, expected: IntegratedBackupSetFence,
) -> None:
    """Recover one verified current copy to a new, still quarantined root.

    Check the complete reviewed set before any destination write. The chosen
    copy is explicit; never try an alternate source on failure. Write the
    trusted quarantine marker durably at each applicable root before copying
    payloads. Refuse existing destinations and retain interrupted evidence.
    A successful return is only exact offline artifact recovery, not execution
    admission, a live replacement or complete backup/deletion certification.
    """
    if not isinstance(expected, IntegratedBackupSetFence):
        raise TypeError("independently trusted current backup inventory required")
    copy_id = validate_storage_identifier(copy_id, label="backup copy")
    if copy_id not in expected.copy_ids:
        raise CompositeDeletionError("backup copy is not in the reviewed inventory")
    root, dest = Path(root).absolute(), Path(destination).absolute()
    if (dest.parent.resolve() != dest.parent or dest.resolve() != dest
            or dest.is_relative_to(root)):
        raise CompositeDeletionError("restore destination must be direct and outside backup set")
    # Keep FileExistsError distinct; never remove, overwrite or re-seal a
    # previous destination to make a retry look successful.
    if os.path.lexists(dest):
        raise FileExistsError(dest)
    try:
        before = _review_backup_set(root, expected)
        source = root / copy_id
        source_stamps = {p: stamp for p, stamp in before.items()
                         if p.is_relative_to(source)}
        marker = _marker(expected.current.execution.canonical)
        dest.mkdir(mode=0o700, exist_ok=False)
        _sync_directory(dest.parent)
        _write_new(dest / DELETION_CANDIDATE_MANIFEST, [marker])
        _sync_directory(dest)

        # Both child roots are themselves recognized quarantine boundaries.
        # Publish their marker before making any journal or database visible.
        for child in ("history", "execution"):
            target = dest / child
            target.mkdir(mode=0o700)
            _sync_directory(dest)
            _write_new(target / DELETION_CANDIDATE_MANIFEST, [marker])
            _sync_directory(target)
            (target / expected.current.execution.canonical.session_id).mkdir(mode=0o700)
            _sync_directory(target)

        for path, stamp in sorted(source_stamps.items()):
            if stat.S_ISDIR(stamp[2]) or path.name == DELETION_CANDIDATE_MANIFEST:
                continue
            _copy_reviewed_file(path, dest / path.relative_to(source), stamp)
        for directory in sorted(
                (p for p, s in source_stamps.items() if stat.S_ISDIR(s[2])),
                key=lambda p: len(p.parts), reverse=True):
            _sync_directory(dest / directory.relative_to(source))
        require_integrated_deletion_candidate(dest, expected.current)
        if before != _backup_stamps(root, expected):
            raise CompositeDeletionError("backup set changed during restore")
    except OSError as exc:
        raise CompositeDeletionError("backup restoration could not be verified") from exc
