"""Refuse ordinary mutable-store access to a staged deletion generation.

A local marker is a refusal signal, never restore authority. These checks
are for cooperating callers, not an atomic external filesystem transition.
"""
from pathlib import Path

from swaag.events import DELETION_CANDIDATE_MANIFEST


def deletion_candidate_observed(root: Path) -> bool:
    """An observed marker on either ancestry is a refusal, not read authority.

    Integrated staging publishes the outer marker before its child roots.
    An interrupted child without its own marker must not be initialized as
    ordinary mutable storage. Check both the supplied and resolved ancestry,
    including existing ancestors of an absent root. This is a cooperating
    caller check, not an atomic path traversal or external writer fence.
    """
    try:
        supplied = Path(root).expanduser().absolute()
        resolved = supplied.resolve(strict=False)
    except (OSError, RuntimeError):
        return True
    checked = set()
    for path in (supplied, resolved):
        for directory in (path, *path.parents):
            if directory in checked:
                continue
            checked.add(directory)
            marker = directory / DELETION_CANDIDATE_MANIFEST
            try:
                # A dangling marker or inaccessible location is not absence.
                marker.lstat()
            except FileNotFoundError:
                continue
            except OSError:
                return True
            return True
    return False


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
