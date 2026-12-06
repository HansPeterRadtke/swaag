"""Cross-process single-writer ownership for active session turns."""
from __future__ import annotations

import fcntl
import threading
from contextlib import contextmanager
from functools import wraps

from swaag.utils import scoped_storage_path


_ownership = threading.local()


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
    """Serialize receipt acceptance/withdrawal with the short action commit fence."""
    with _session_lock(history, session_id, 'controls.lock') as acquired:
        yield acquired


@contextmanager
def worker_lifecycle_lock(root, worker_id):
    """Stable worker API admission/archive fence, outside the active history tree.

    The archive removes the active session directory, including its legacy
    execution lock. Never use that removable inode as the sole fence until
    the durable worker archive mark is committed.
    """
    directory = scoped_storage_path(root, "worker_lifecycle_locks", label="worker lock directory")
    path = scoped_storage_path(directory, worker_id, label="worker_id")
    with _path_lock(path, blocking=False, reentrant=False) as acquired:
        yield acquired


@contextmanager
def _session_lock(history, session_id, filename, *, blocking=True, reentrant=True):
    path = history.active_run_path(session_id).with_name(filename)
    with _path_lock(path, blocking=blocking, reentrant=reentrant) as acquired:
        yield acquired


@contextmanager
def _path_lock(path, *, blocking=True, reentrant=True):
    key = str(path.resolve())
    held = _held_locks()
    if key in held:
        yield reentrant
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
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
        with session_execution_lock(self.history, state.session_id):
            return method(self, state, *args, **kwargs)
    return wrapped
