"""Cross-process single-writer ownership for active session turns."""
from __future__ import annotations

import fcntl
import os
import stat
import threading
from contextlib import contextmanager
from functools import wraps
from pathlib import Path

from swaag.history_quarantine import DeletionCandidateGuard
from swaag.utils import scoped_storage_path, validate_storage_identifier


_ownership = threading.local()
SESSION_CONTROL_LOCK_DIRECTORY = ".session-control-locks"


def _held_locks():
    held = getattr(_ownership, "held", None)
    if held is None:
        held = _ownership.held = set()
    return held


class SessionExecutionReservation:
    """Reserve the native session lock before queue admission, then adopt it
    in the worker thread. The submitter itself is not a reentrant owner."""

    def __init__(self, path, stream):
        self._key = str(path.resolve())
        self._stream = stream
        self._active = False

    @contextmanager
    def activate(self):
        held = _held_locks()
        if self._stream is None or self._active or self._key in held:
            raise RuntimeError("Cannot adopt session execution reservation")
        self._active = True
        held.add(self._key)
        try:
            yield
        finally:
            held.remove(self._key)
            self._active = False

    def close(self):
        if self._active:
            raise RuntimeError("Cannot close an active session reservation")
        if self._stream is not None:
            self._stream.close()
            self._stream = None


def try_reserve_session_execution(history, session_id):
    """Acquire the existing execution lock without waiting or reentering."""
    # Worker admission must not create an execution inode after a direct
    # archive removed its active source. Hold control only during the
    # nonblocking acquisition; an existing execution owner always wins.
    with session_control_lock(history, session_id):
        if not history.history_path(session_id).is_file():
            raise ValueError(f"Session {session_id} has no active history")
        path = history.active_run_path(session_id).with_name("execution.lock")
        path.parent.mkdir(parents=True, exist_ok=True)
        stream = path.open("a")
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return SessionExecutionReservation(path, stream)
        except BlockingIOError:
            stream.close()
            return None
        except BaseException:
            stream.close()
            raise


@contextmanager
def session_execution_lock(history, session_id, *, blocking=True, reentrant=True):
    with _session_lock(history, session_id, 'execution.lock', blocking=blocking,
                       reentrant=reentrant) as acquired:
        yield acquired


@contextmanager
def session_control_lock(history, session_id):
    """Stable short mutation fence shared by receipts, canonical writers and archives.

    The active session directory can be removed while an archive is committed.
    A waiter must not reopen a different lock inode under that removed tree.
    The lock has no history payload and is not a deletion/restore authority.
    """
    history._require_not_deletion_candidate()
    sid = validate_storage_identifier(session_id, label="session_id")
    directory = Path(history.root).expanduser().resolve() / SESSION_CONTROL_LOCK_DIRECTORY
    path = directory / sid
    with _path_lock(path, private=True) as acquired:
        history._require_not_deletion_candidate()
        yield acquired


@contextmanager
def worker_lifecycle_lock(root, worker_id):
    """Stable worker API admission/archive fence, outside the active history tree.

    The archive removes the active session directory, including its legacy
    execution lock. Never use that removable inode as the sole fence until
    the durable worker archive mark is committed.
    """
    deletion_guard = DeletionCandidateGuard(root)
    deletion_guard.require()
    directory = scoped_storage_path(root, "worker_lifecycle_locks", label="worker lock directory")
    path = scoped_storage_path(directory, worker_id, label="worker_id")
    with _path_lock(path, blocking=False, reentrant=False) as acquired:
        deletion_guard.require()
        yield acquired


@contextmanager
def _session_lock(history, session_id, filename, *, blocking=True, reentrant=True):
    history._require_not_deletion_candidate()
    path = history.active_run_path(session_id).with_name(filename)
    with _path_lock(path, blocking=blocking, reentrant=reentrant) as acquired:
        history._require_not_deletion_candidate()
        yield acquired


def _open_private_lock(path):
    # Only content-free, private, directly owned metadata may serve as a
    # stable control lock. Do not follow a link or truncate unknown content.
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    directory = path.parent.lstat()
    if (not stat.S_ISDIR(directory.st_mode) or directory.st_uid != os.getuid()
            or directory.st_mode & 0o077):
        raise RuntimeError("Unsafe session control lock directory")
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or info.st_mode & 0o077 or info.st_nlink != 1 or info.st_size):
            raise RuntimeError("Unsafe session control lock file")
        return os.fdopen(fd, "r+b")
    except BaseException:
        os.close(fd)
        raise


@contextmanager
def _path_lock(path, *, blocking=True, reentrant=True, private=False):
    key = str(path.absolute()) if private else str(path.resolve())
    held = _held_locks()
    if key in held:
        yield reentrant
        return
    if not private:
        path.parent.mkdir(parents=True, exist_ok=True)
    with (_open_private_lock(path) if private else path.open('a')) as stream:
        acquired = False
        try:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
                acquired = True
                held.add(key)
            except BlockingIOError:
                pass
            yield acquired
        finally:
            if acquired:
                held.remove(key)
                fcntl.flock(stream, fcntl.LOCK_UN)


def exclusive_control_mutation(method):
    @wraps(method)
    def wrapped(self, session_id, *args, **kwargs):
        with session_control_lock(self, session_id):
            return method(self, session_id, *args, **kwargs)
    return wrapped


def exclusive_session_turn(method):
    @wraps(method)
    def wrapped(self, state, *args, **kwargs):
        # A concurrent direct request must never wait forever behind an active
        # turn. Worker reservations remain reentrant in their adopted thread;
        # unrelated callers fail immediately and can retry or enqueue explicitly.
        with session_execution_lock(
            self.history, state.session_id, blocking=False
        ) as acquired:
            if not acquired:
                raise RuntimeError(
                    "Session already has an active turn; concurrent direct request refused"
                )
            return method(self, state, *args, **kwargs)
    return wrapped
