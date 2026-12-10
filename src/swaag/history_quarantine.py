"""Refuse ordinary mutable-store access to a staged deletion generation.

A local marker is a refusal signal, never restore authority. These checks
are for cooperating callers, not an atomic external filesystem transition.
"""
from pathlib import Path

from swaag.events import DELETION_CANDIDATE_MANIFEST


def deletion_candidate_observed(root: Path) -> bool:
    """Only verified absence of the marker permits ordinary storage access."""
    marker = Path(root).expanduser() / DELETION_CANDIDATE_MANIFEST
    try:
        # lstat also observes a dangling symlink; inaccessible is not absent.
        marker.lstat()
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return True


class DeletionCandidateGuard:
    """A per-store fence that remains closed after quarantine is observed."""

    def __init__(self, root: Path):
        self._root = Path(root).expanduser()
        self._quarantined = False

    def require(self) -> None:
        if not self._quarantined:
            self._quarantined = deletion_candidate_observed(self._root)
        if self._quarantined:
            raise RuntimeError("Staged history deletion candidate is quarantined")
