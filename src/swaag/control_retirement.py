"""Content-free terminal control identities and exact legacy-copy boundaries.

Internal deletion-coordinator components, not user deletion authorization.
Callers must quiesce consumers and independently review every controlled copy.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import stat

from swaag.utils import validate_storage_identifier

TERMINAL_CONTROL_STATES = frozenset({"processed", "canceled"})
CONTROL_PROJECTION_DIRS = ("control_inbox", "control_processed")
# Safety envelope for this bounded legacy JSON format, not a configurable
# truncation policy. Oversized files require a separately qualified reader.
_MAX_PROJECTION_BYTES = 16 * 1024 * 1024

CONTROL_RETIREMENT_MIGRATION = (
    """ALTER TABLE control_messages ADD COLUMN payload_retired INTEGER NOT NULL
        DEFAULT 0 CHECK(payload_retired IN (0,1))""",
    """CREATE TRIGGER retired_control_shape BEFORE UPDATE ON control_messages
        WHEN NEW.payload_retired=1 AND (
            OLD.status NOT IN ('processed','canceled')
            OR NEW.status IS NOT OLD.status OR NEW.session_id IS NOT OLD.session_id
            OR NEW.control_id IS NOT OLD.control_id OR NEW.created_at IS NOT OLD.created_at
            OR NEW.processed_at IS NOT OLD.processed_at OR NEW.priority IS NOT OLD.priority
            OR NEW.message<>'' OR NEW.source<>'' OR NEW.authority_json<>'[]')
        BEGIN SELECT RAISE(ABORT, 'retired control cannot retain payload or change outcome'); END""",
    """CREATE TRIGGER retired_control_immutable_update BEFORE UPDATE ON control_messages
        WHEN OLD.payload_retired=1 AND (
            NEW.payload_retired<>1 OR NEW.control_id IS NOT OLD.control_id
            OR NEW.status IS NOT OLD.status OR NEW.session_id IS NOT OLD.session_id
            OR NEW.created_at IS NOT OLD.created_at OR NEW.processed_at IS NOT OLD.processed_at
            OR NEW.priority IS NOT OLD.priority
            OR NEW.message<>'' OR NEW.source<>'' OR NEW.authority_json<>'[]')
        BEGIN SELECT RAISE(ABORT, 'retired control is immutable'); END""",
    """CREATE TRIGGER retired_control_immutable_delete BEFORE DELETE ON control_messages
        WHEN OLD.payload_retired=1
        BEGIN SELECT RAISE(ABORT, 'retired control is immutable'); END""",
    """CREATE TRIGGER retired_control_immutable_insert BEFORE INSERT ON control_messages
        WHEN NEW.payload_retired=1 OR EXISTS (
            SELECT 1 FROM control_messages WHERE control_id=NEW.control_id AND payload_retired=1)
        BEGIN SELECT RAISE(ABORT, 'retired control cannot be inserted or replaced'); END""",
)


class ControlPayloadRetired(RuntimeError):
    """The original control identity is retained, but its payload cannot be replayed."""


class ControlRetirementIncomplete(RuntimeError):
    """A terminal payload retirement cannot certify legacy projection cleanup."""


@dataclass(frozen=True, order=True, slots=True)
class RetiredControl:
    session_id: str
    control_id: str
    status: str

    def __post_init__(self):
        validate_storage_identifier(self.session_id, label="session_id")
        validate_storage_identifier(self.control_id, label="control_id")
        if not isinstance(self.status, str) or self.status not in TERMINAL_CONTROL_STATES:
            raise ValueError("invalid retired control outcome")


def _unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate legacy projection field")
        result[key] = value
    return result


def _identity(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def projection_paths(root: Path, receipt: RetiredControl):
    """Return exact known paths, rejecting symlinked storage boundaries."""
    root = Path(root).absolute()
    session = root / receipt.session_id
    for directory in (root, session):
        try:
            st = directory.lstat()
        except FileNotFoundError:
            continue
        if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
            raise ControlRetirementIncomplete("control projection storage is not an owned directory")
        if directory.resolve() != directory:
            raise ControlRetirementIncomplete("control projection storage has an indirect path")
    for name in CONTROL_PROJECTION_DIRS:
        directory = session / name
        try:
            st = directory.lstat()
        except FileNotFoundError:
            continue
        if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
            raise ControlRetirementIncomplete("control projection directory is unsafe")
        yield directory / (receipt.control_id + ".json")


def inspect_projection(path: Path, receipt: RetiredControl, original=None):
    """Verify one exact owned projection; no path is removed on a failed check.

    Before the SQL commit, compare the accepted payload to the file. On a
    later retry the original is deliberately unavailable, so only its exact
    reviewed receipt identity and recognized projection shape authorize cleanup.
    """
    try:
        initial = path.lstat()
    except FileNotFoundError:
        return None
    if (not stat.S_ISREG(initial.st_mode) or initial.st_uid != os.getuid()
            or initial.st_nlink != 1 or initial.st_size > _MAX_PROJECTION_BYTES):
        raise ControlRetirementIncomplete("control projection is not a bounded, singly linked owned file")
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            opened = os.fstat(stream.fileno())
            if _identity(opened) != _identity(initial):
                raise ControlRetirementIncomplete("control projection changed during inspection")
            raw = stream.read(_MAX_PROJECTION_BYTES + 1)
            if len(raw) > _MAX_PROJECTION_BYTES:
                raise ControlRetirementIncomplete("control projection exceeds the supported bound")
            if _identity(os.fstat(stream.fileno())) != _identity(initial):
                raise ControlRetirementIncomplete("control projection changed during inspection")
        payload = json.loads(raw, object_pairs_hook=_unique_json_object)
        if (not isinstance(payload, dict) or payload.get("session_id") != receipt.session_id
                or payload.get("control_id") != receipt.control_id
                or not isinstance(payload.get("message"), str)
                or not isinstance(payload.get("source"), str)
                or not isinstance(payload.get("authority", []), list)
                or set(payload) - {"session_id", "control_id", "message", "source",
                                    "authority", "status", "created_at", "priority",
                                    "processed_at"}):
            raise ControlRetirementIncomplete("control projection identity or shape is unverified")
        if original is not None and (
                payload["message"] != original["message"] or payload["source"] != original["source"]
                or payload.get("authority", []) != json.loads(original["authority_json"])):
            raise ControlRetirementIncomplete("control projection differs from the accepted receipt")
    except (OSError, ValueError, TypeError) as exc:
        raise ControlRetirementIncomplete("control projection could not be verified") from None
    return _identity(initial)


def remove_verified_projection(path: Path, receipt: RetiredControl, expected_identity):
    if expected_identity is None:
        return
    if inspect_projection(path, receipt) != expected_identity:
        raise ControlRetirementIncomplete("control projection changed before cleanup")
    try:
        path.unlink()
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        raise ControlRetirementIncomplete("retired control projection cleanup is incomplete") from None


def sync_control_projection_directories(root: Path, receipt: RetiredControl):
    """Make absence durable even when resuming after unlink but before fsync."""
    for path in projection_paths(root, receipt):
        try:
            fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError:
            raise ControlRetirementIncomplete("retired control projection directory sync failed") from None


def require_no_control_projections(root: Path, receipt: RetiredControl):
    for path in projection_paths(root, receipt):
        if os.path.lexists(path):
            raise ControlRetirementIncomplete("retired control retains a legacy file projection")
