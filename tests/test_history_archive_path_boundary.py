"""Private archive fixtures only: no external files or actual owner history."""
from contextlib import closing
from pathlib import Path
import os
import shutil
import sqlite3

import pytest

from swaag.events import DELETION_CANDIDATE_MANIFEST
from swaag.history import HistoryStore
from swaag.history_archive import HistoryArchiveStore


def make_archive(root, sid, content):
    store = HistoryStore(root)
    state = store.create(session_id=sid, config_fingerprint="fixture", model_base_url="http://fixture")
    store.record_event(state, "error", {"operation":"fixture","error_type":"Fixture","error":content})
    events = store.read_history(sid)
    entry = store.archive_session(sid, remove_active=False)
    return Path(entry["shard_path"]), events


def alter(root, sid, path):
    with closing(sqlite3.connect(root / "archives/catalog.sqlite3")) as db:
        with db:
            db.execute("UPDATE archived_sessions SET shard_path=? WHERE session_id=?", (str(path), sid))


def read(store, method, sid):
    if method == "resolve":
        return store.resolve(sid)
    if method == "events":
        return store.read_events(sid)
    return store.search(sid, "FOREIGN_ARCHIVE_MARKER")


@pytest.mark.parametrize("method", ["resolve", "events", "search"])
@pytest.mark.parametrize("damage", ["outside", "other_session", "shard_symlink", "shard_hardlink", "month_symlink"])
def test_redirected_archive_refused(tmp_path, method, damage):
    root = tmp_path / "history"
    shard, _ = make_archive(root, "first", "OWN_ARCHIVE_MARKER")
    if damage == "other_session":
        foreign, _ = make_archive(root, "second", "FOREIGN_ARCHIVE_MARKER")
    else:
        foreign, _ = make_archive(tmp_path / "independent", "second", "FOREIGN_ARCHIVE_MARKER")
    store = HistoryArchiveStore(root)
    if damage in {"outside", "other_session"}:
        alter(root, "first", foreign)
    elif damage == "month_symlink":
        saved = shard.parent.with_name("preserved-month")
        shard.parent.rename(saved)
        # Keep the original file and provide a same-name foreign fixture.
        substitute = foreign.parent / shard.name
        shutil.copyfile(foreign, substitute)
        shard.parent.symlink_to(foreign.parent, target_is_directory=True)
    else:
        shard.rename(shard.with_name("preserved.sqlite3"))
        if damage == "shard_symlink":
            shard.symlink_to(foreign)
        else:
            os.link(foreign, shard)
    before = foreign.read_bytes()
    with pytest.raises(RuntimeError, match="Archive"):
        read(store, method, "first")
    assert foreign.read_bytes() == before


@pytest.mark.parametrize("method", ["events", "search"])
def test_foreign_content_at_exact_locator_refused(tmp_path, method):
    root = tmp_path / "history"
    shard, _ = make_archive(root, "first", "OWN_ARCHIVE_MARKER")
    foreign, _ = make_archive(tmp_path / "independent", "second", "FOREIGN_ARCHIVE_MARKER")
    saved = shard.with_name("preserved.sqlite3")
    shard.rename(saved)
    shutil.copyfile(foreign, shard)
    before = shard.read_bytes()
    with pytest.raises(RuntimeError, match="foreign session"):
        read(HistoryArchiveStore(root), method, "first")
    assert shard.read_bytes() == before and saved.is_file()


@pytest.mark.parametrize("damage", ["catalog_symlink", "catalog_hardlink", "archive_directory_symlink"])
def test_catalog_redirection_refused_before_initialization(tmp_path, damage):
    root = tmp_path / "history"
    root.mkdir()
    foreign_root = tmp_path / "independent"
    make_archive(foreign_root, "second", "FOREIGN_ARCHIVE_MARKER")
    source = foreign_root / "archives/catalog.sqlite3"
    before = source.read_bytes()
    archive = root / "archives"
    if damage == "archive_directory_symlink":
        archive.symlink_to(source.parent, target_is_directory=True)
    else:
        archive.mkdir()
        catalog = archive / source.name
        if damage == "catalog_symlink":
            catalog.symlink_to(source)
        else:
            os.link(source, catalog)
    with pytest.raises(RuntimeError, match="Archive"):
        HistoryArchiveStore(root)
    assert source.read_bytes() == before


@pytest.mark.parametrize("method", ["events", "search"])
def test_marker_observed_after_resolution_refuses_shard(tmp_path, monkeypatch, method):
    root = tmp_path / "history"
    make_archive(root, "first", "OWN_ARCHIVE_MARKER")
    store = HistoryArchiveStore(root)
    original = store.resolve
    def resolve_and_mark(ref):
        entry = original(ref)
        (root / DELETION_CANDIDATE_MANIFEST).touch()
        return entry
    monkeypatch.setattr(store, "resolve", resolve_and_mark)
    with pytest.raises(RuntimeError, match="quarantined"):
        read(store, method, "first")


def test_archive_read_literal_root_with_uri_characters(tmp_path):
    root = tmp_path / "literal?archive#%root"
    _, events = make_archive(root, "first", "OWN_ARCHIVE_MARKER")
    store = HistoryArchiveStore(root)
    assert store.read_events("first") == events
    hits = store.search("first", "OWN_ARCHIVE_MARKER")
    assert len(hits) == 1 and "OWN_ARCHIVE_MARKER" in hits[0]["content"]


def test_archive_relative_root_still_reads_exact_session(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = Path("relative")
    _, events = make_archive(root, "first", "OWN_ARCHIVE_MARKER")
    store = HistoryArchiveStore(root)
    assert store.read_events("first") == events
