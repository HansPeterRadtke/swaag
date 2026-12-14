"""Offline large-history CLI must not enter any ordinary agent runtime."""
import json
import os
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from swaag import cli
from swaag.history_deletion_streaming import (
    stage_streaming_canonical_deletion_candidate,
)
from tests.test_history_deletion_streaming import reviewed
from tests.test_history_deletion_candidate import SID, ERASE, KEEP


@pytest.fixture
def offline(tmp_path, reviewed, monkeypatch):
    source, args, _ = reviewed
    candidate = tmp_path / "candidate"
    fence = stage_streaming_canonical_deletion_candidate(source, candidate, **args)
    external = tmp_path / "trusted-fence.json"
    external.write_text(json.dumps(fence.to_payload(), indent=2))
    external.chmod(0o600)
    def forbidden(*args, **kwargs):
        pytest.fail("ordinary agent initialization attempted")
    monkeypatch.setattr(cli, "load_config", forbidden)
    monkeypatch.setattr(cli, "AgentRuntime", forbidden)
    monkeypatch.setattr(cli, "configure_operations_log", forbidden)
    monkeypatch.setattr(cli, "HistoryStore", forbidden)
    monkeypatch.setenv("SWAAG_CONFIG", str(tmp_path / "untrusted-config.toml"))
    return candidate, fence, external


def invoke(candidate, external, action, *options):
    return cli.main(["history-stream", action, "--candidate", str(candidate),
                     "--fence", str(external), *options])


def snapshot(root):
    return {str(p.relative_to(root)): p.read_bytes()
            for p in root.rglob("*") if p.is_file() and not p.is_symlink()}


def test_verified_cli_window_and_metadata_only_verification(tmp_path, offline, capsys):
    candidate, fence, external = offline
    before = snapshot(tmp_path)
    assert invoke(candidate, external, "verify") == 0
    result = json.loads(capsys.readouterr().out)
    assert result == {"verified": True, "scope": "canonical_offline_inspection_only",
                      "fence": fence.to_payload()}
    assert invoke(candidate, external, "window", "--start-sequence", "2",
                  "--limit", "3") == 0
    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert result["verified"] and result["fence"] == fence.to_payload()
    assert [event["sequence"] for event in result["events"]] == [2, 3, 4]
    assert ERASE not in captured.out
    assert captured.err == ""
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("damage", ["wrong_fence", "duplicate_fence_key", "oversize_fence",
                                    "indirect_fence", "hardlinked_fence", "inside_candidate",
                                    "world_readable_fence", "corrupt_suffix", "budget",
                                    "missing_fence", "config"])
def test_offline_cli_refuses_without_output_or_writes(tmp_path, offline, capsys, damage):
    candidate, fence, external = offline
    options = ["--start-sequence", "1", "--limit", "1"]
    if damage == "wrong_fence":
        external.write_text(json.dumps(replace(fence, sha256="0"*64).to_payload()))
    elif damage == "duplicate_fence_key":
        raw = json.dumps(fence.to_payload())
        external.write_text(raw.replace('{"version":', '{"version": 1, "version":', 1))
    elif damage == "oversize_fence":
        external.write_bytes(b" "* (512*1024+1))
    elif damage == "indirect_fence":
        actual = tmp_path / "actual.json"
        external.rename(actual)
        external.symlink_to(actual)
    elif damage == "hardlinked_fence":
        os.link(external, tmp_path / "second-name.json")
    elif damage == "inside_candidate":
        inner = candidate / "fence.json"
        external.rename(inner)
        external = inner
    elif damage == "world_readable_fence":
        external.chmod(0o644)
    elif damage == "corrupt_suffix":
        journal = candidate / SID / "complete_history.jsonl"
        with journal.open("ab") as stream:
            stream.write(b" ")
    elif damage == "budget":
        options.extend(["--max-bytes", "1"])
    elif damage == "missing_fence":
        external = tmp_path / "absent.json"
    before = snapshot(tmp_path)
    if damage == "config":
        rc = cli.main(["--config", "never-load.toml", "history-stream", "verify",
                       "--candidate", str(candidate), "--fence", str(external)])
    else:
        rc = invoke(candidate, external, "window", *options)
    captured = capsys.readouterr()
    assert rc == 1
    assert captured.out == "" and "ERROR:" in captured.err
    assert ERASE not in captured.err
    assert snapshot(tmp_path) == before
