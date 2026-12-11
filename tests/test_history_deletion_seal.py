"""Fresh-byte seal, exact relocation and logically invisible stale storage."""
from contextlib import closing
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3

import pytest

from swaag.history import HistoryStore, HistoryDeletionGapError
from swaag.history_deletion_admission import (
    CompositeDeletionError, require_composite_deletion_candidate,
)
from swaag.history_deletion_seal import (
    CandidateFileCommitment, SealedCompositeDeletionFence,
    stage_sealed_composite_deletion_candidate, require_sealed_composite_deletion_candidate,
)
from tests.test_history_deletion_admission import original_fixture, digest_tree
from tests.test_history_deletion_candidate import ERASE, KEEP, SID
from tests.test_history_deletion_byte_residue_witness import inject_unused_page_residue


def sealed_fixture(tmp_path):
    fixture, events, fence = original_fixture(tmp_path)
    before = digest_tree(fixture[0].root)
    dest = tmp_path / "candidate"
    seal = stage_sealed_composite_deletion_candidate(dest, events, fence)
    assert digest_tree(fixture[0].root) == before
    return fixture, events, fence, dest, seal, before


def test_sealed_candidate_exact_byte_relocation_preserves_original(tmp_path):
    fixture, events, fence, dest, seal, before = sealed_fixture(tmp_path)
    serialized = json.dumps(seal.to_payload())
    trusted = SealedCompositeDeletionFence.from_payload(json.loads(serialized))
    assert trusted == seal and trusted.composite == fence
    assert ERASE not in serialized
    assert len(seal.files) == 5
    assert {item.relative_path: item.sha256 for item in seal.files} == digest_tree(dest)
    restored = tmp_path / "exact-copy"
    shutil.copytree(dest, restored)
    copied = digest_tree(restored)
    require_sealed_composite_deletion_candidate(restored, trusted)
    assert digest_tree(restored) == copied == digest_tree(dest)
    assert all(ERASE.encode() not in p.read_bytes() for p in restored.rglob("*") if p.is_file())
    reader = HistoryStore(restored)
    assert reader.read_history(SID) == list(events)
    assert KEEP in json.dumps(reader.query_history_details(SID, KEEP)["matches"])
    with pytest.raises(HistoryDeletionGapError):
        reader.rebuild_from_history(SID)
    assert digest_tree(restored) == copied
    assert digest_tree(fixture[0].root) == before


@pytest.mark.parametrize("name", ["history.sqlite3", "derived_embeddings.sqlite3",
                                 "orchestrator_operations.sqlite3"])
def test_seal_refuses_logically_equivalent_residual_bytes(tmp_path, name):
    fixture, _, fence, dest, seal, original = sealed_fixture(tmp_path)
    inject_unused_page_residue(dest / name)
    # Logical verifier still accepts the same supported rows/schema.
    require_composite_deletion_candidate(dest, fence)
    before = digest_tree(dest)
    with pytest.raises(CompositeDeletionError, match="bytes differ"):
        require_sealed_composite_deletion_candidate(dest, seal)
    assert digest_tree(dest) == before
    assert digest_tree(fixture[0].root) == original


@pytest.mark.parametrize("damage", ["manifest", "journal", "old_store", "extra_file",
                                    "sidecar", "link", "different_trusted_digest"])
def test_sealed_restore_rejects_mixed_or_changed_generation(tmp_path, damage):
    fixture, _, _, dest, seal, original = sealed_fixture(tmp_path)
    if damage == "manifest":
        p = dest / ".history-deletion-candidate.json"
        # Obtain the manifest from the exact declared file list, not a
        # guessed filename.
        p = next(dest / f.relative_path for f in seal.files
                 if f.relative_path.endswith(".json"))
        with p.open("ab") as stream:
            stream.write(b" ")
    elif damage == "journal":
        with (dest/SID/"complete_history.jsonl").open("ab") as stream:
            stream.write(b" ")
    elif damage == "old_store":
        shutil.copyfile(fixture[0].root/"history.sqlite3", dest/"history.sqlite3")
    elif damage == "extra_file":
        (dest/"unreviewed").write_text(ERASE)
    elif damage == "sidecar":
        (dest/"history.sqlite3-wal").touch()
    elif damage == "link":
        p = dest/"derived_embeddings.sqlite3"
        target = tmp_path/"unreviewed-store"
        p.rename(target)
        p.symlink_to(target)
    else:
        f = seal.files[0]
        seal = replace(seal, files=(replace(f, sha256="0"*64), *seal.files[1:]))
    before = digest_tree(dest)
    with pytest.raises(CompositeDeletionError):
        require_sealed_composite_deletion_candidate(dest, seal)
    assert digest_tree(dest) == before and digest_tree(fixture[0].root) == original


def test_seal_cannot_be_recaptured_from_existing_root(tmp_path):
    fixture, events, fence, dest, seal, original = sealed_fixture(tmp_path)
    inject_unused_page_residue(dest/"history.sqlite3")
    before = digest_tree(dest)
    with pytest.raises(FileExistsError):
        stage_sealed_composite_deletion_candidate(dest, events, fence)
    assert digest_tree(dest) == before
    with pytest.raises(CompositeDeletionError):
        require_sealed_composite_deletion_candidate(dest, seal)
    assert digest_tree(fixture[0].root) == original


def test_sealed_manifest_strict_inventory_and_independent_authority(tmp_path):
    _, _, fence, dest, seal, _ = sealed_fixture(tmp_path)
    with pytest.raises(TypeError):
        require_sealed_composite_deletion_candidate(dest, fence)
    payload = seal.to_payload()
    for mutation in (
        lambda p: p.update(version=True),
        lambda p: p.update(extra="unknown"),
        lambda p: p["files"].pop(),
        lambda p: p["files"].__setitem__(0, p["files"][1]),
        lambda p: p["files"][0].update(relative_path="../outside"),
        lambda p: p["files"][0].update(byte_count=True),
        lambda p: p["files"][0].update(byte_count=192*1024*1024+1),
        lambda p: p["files"][0].update(sha256="invalid"),
        lambda p: p["files"][0].update(extra="unknown"),
    ):
        altered = json.loads(json.dumps(payload))
        mutation(altered)
        with pytest.raises(ValueError):
            SealedCompositeDeletionFence.from_payload(altered)


def test_combined_actual_projection_archive_and_embedding_source_seal(tmp_path):
    # One reviewed original contains the previously separate derivative
    # classes together: canonical, mixed receipts, projections, vectors,
    # and a redundant immutable archive. No actual user history involved.
    from swaag.history_deletion_review import compile_reviewed_projected_deletion
    from swaag.history_deletion_archive import ArchiveSourceReview
    from tests.test_history_deletion_embedding_review import build_index, original_index_review
    from tests.test_history_deletion_projection_review import inventory
    from tests.test_history_deletion_mixed import SID as mixed_sid, ERASE as erased, KEEP as kept
    root, review, events, _, _ = build_index(tmp_path)
    store = HistoryStore(root)
    arch = store.archive_session(mixed_sid, remove_active=False)
    shard = Path(arch["shard_path"])
    catalog = root/"archives/catalog.sqlite3"
    catalog.parent.chmod(0o700)
    shard.parent.chmod(0o700)
    catalog.chmod(0o600)
    shard.chmod(0o400)
    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    archive_review = ArchiveSourceReview(shard.parent.name, len(events), digest(catalog), digest(shard))
    before = digest_tree(root)
    candidate, fence, controls, ops = compile_reviewed_projected_deletion(
        root, **review, projection_dispositions=inventory(root,events),
        embedding_review=original_index_review(root), archive_review=archive_review)
    dest = tmp_path/"sealed_combined"
    seal = stage_sealed_composite_deletion_candidate(
        dest,candidate,fence,retained_controls=controls,retained_operations=ops)
    require_sealed_composite_deletion_candidate(dest,
        SealedCompositeDeletionFence.from_payload(json.loads(json.dumps(seal.to_payload()))))
    assert digest_tree(root)==before
    assert erased.encode() in shard.read_bytes()
    assert all(erased.encode() not in p.read_bytes() for p in dest.rglob("*") if p.is_file())
    assert kept in json.dumps([e.payload for e in candidate])
    assert not (dest/"archives").exists()
    assert fence.retained_controls and fence.retained_operations
    assert len(seal.files)==5
