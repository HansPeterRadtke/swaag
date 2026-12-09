"""Refuse ordinary mutable-store access to a staged deletion generation.

A local marker is a refusal signal, never restore authority. These checks
are for cooperating callers, not an atomic external filesystem transition.
"""
from pathlib import Path

from swaag.events import DELETION_CANDIDATE_MANIFEST


class DeletionCandidateGuard:
    """A per-store fence that remains closed after quarantine is observed."""

    def __init__(self, root: Path):
        self._marker = Path(root).expanduser() / DELETION_CANDIDATE_MANIFEST
        self._quarantined = False

    def require(self) -> None:
        if not self._quarantined:
            try:
                # lstat observes a dangling symlink as well as a normal
                # marker. Only confirmed absence permits ordinary use.
                self._marker.lstat()
            except FileNotFoundError:
                return
            except OSError:
                # An inaccessible marker is not a verified absence.
                self._quarantined = True
            else:
                self._quarantined = True
        raise RuntimeError("Staged history deletion candidate is quarantined")
