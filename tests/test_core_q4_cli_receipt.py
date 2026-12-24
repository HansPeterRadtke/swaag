"""Actual core CLI/transport lifecycle with an isolated, deterministic broker helper."""
import json
import subprocess
from contextlib import contextmanager

import pytest

from swaag import cli, core_q4
from tests.test_core_q4 import FakeBooking, profile


def invoke(monkeypatch, capsys, make_config, *, admission=None, metadata=None,
           release="released", command=0, mismatch=False, config_bad=False,
           release_error=False):
    cfg = profile(make_config)
    if config_bad:
        cfg.model.cache_enabled = True
    helpers = []
    invocations = []

    class Booking(FakeBooking):
        def __init__(self, project, resident, **kw):
            super().__init__(project, resident, **kw)
            self.key = kw["request_key"]
            self.row.update(id=self.id, project=self.project, request_key=self.key)
            self.initial = self.row.copy()
            helpers.append(self)

        def __enter__(self):
            self.entered += 1
            if admission == "booking_request_uncertain":
                self.id = None
                self.row = None
                raise RuntimeError(admission)
            if admission == "local_control_no_new_privileges":
                self.id = None
                self.row = None
                raise RuntimeError(admission)
            if admission == "booking_not_granted":
                self.row.update(state="denied", claims={})
                self.release_state = "denied"
                self.closed += 1  # Actual helper owns failed-enter cleanup.
                raise RuntimeError(admission)
            if admission == "booking_wait_elapsed":
                self.row.update(state="draining")
                self.release_state = "draining"
                self.closed += 1
                raise RuntimeError(admission)
            if admission == "opaque":
                self.id = None
                self.row = None
                raise RuntimeError("PRIVATE_DIAGNOSTIC")
            if mismatch:
                self.row["request_key"] = "unrelated-private-key"
                self.row["claims"] = {}
            return self

        def __exit__(self, *exc):
            assert not self.active_responses
            self.closed += 1
            if release_error:
                raise RuntimeError("PRIVATE_DIAGNOSTIC")
            self.release_state = release
            if release != "unverified":
                self.row["state"] = release

        @contextmanager
        def response(self, path, body=None, *, method, timeout):
            if metadata is not None and path == "/props":
                self.calls.append((method, path, None))
                if metadata == "timeout":
                    raise RuntimeError("service_response_unverified") from TimeoutError("PRIVATE_DIAGNOSTIC")
                if metadata == "control_timeout":
                    raise RuntimeError("control_unverified") from subprocess.TimeoutExpired(
                        ["PRIVATE_DIAGNOSTIC"], 35, output=b"PRIVATE_DIAGNOSTIC",
                        stderr=b"PRIVATE_DIAGNOSTIC")
                if metadata == "refused":
                    raise RuntimeError("service_http_403")
                if metadata == "opaque":
                    raise RuntimeError("PRIVATE_DIAGNOSTIC")
            with super().response(path, body, method=method, timeout=timeout) as response:
                yield response

    def fake_command(args):
        invocations.append(list(args))
        assert core_q4.current_transport() is not None
        if isinstance(command, BaseException):
            raise command
        print("fixture command output")
        return command

    monkeypatch.setattr(core_q4, "_installed_factory", lambda: Booking)
    monkeypatch.setattr("swaag.config.load_config", lambda *a, **k: cfg)
    monkeypatch.setattr(cli, "main", fake_command)
    # No actual helper or model network is reachable in this fixture.
    code = core_q4.main(["ask", "fixed task"])
    assert core_q4.current_transport() is None
    output = capsys.readouterr()
    assert "PRIVATE_DIAGNOSTIC" not in output.err
    assert "unrelated-private-key" not in output.err
    rows = [json.loads(line) for line in output.err.splitlines()]
    receipt = rows[-1]
    assert receipt["event"] == "core_q4_cli_finished"
    assert receipt["receipt_version"] == 1
    assert receipt["command"] == "ask"
    assert receipt["exit_code"] == code
    assert receipt["automatic_replay_allowed"] is False
    assert receipt["command_invoked"] == bool(invocations)
    if helpers:
        assert len(helpers) == 1
        helper = helpers[0]
        assert receipt["request_key"] == helper.key
        assert helper.entered == 1
        assert helper.key.startswith("swaag-core-cli-")
    else:
        helper = None
    return code, receipt, helper, invocations, output, rows


@pytest.mark.parametrize("kind,reason,status", [
    ("timeout", "transport_timeout", None),
    ("control_timeout", "control_unverified", None),
    ("refused", "service_http_refused", 403),
    ("opaque", "metadata_unverified", None),
])
@pytest.mark.parametrize("release", ["released", "draining", "unverified"])
def test_failed_initial_metadata_has_final_receipt_without_task(
        monkeypatch, capsys, make_config, kind, reason, status, release):
    code, r, h, calls, out, rows = invoke(
        monkeypatch, capsys, make_config, metadata=kind, release=release)
    assert code == 1 and not calls and out.out == ""
    assert len(rows) == 1 and r["command_exit_code"] is None
    failure = dict(r["failure"])
    if kind == "control_timeout":
        observation = failure.pop("control_observation")
        assert observation["failure_kind"] == "subprocess_timeout"
        assert observation["transport_elapsed_seconds"] >= 0
    assert failure == {
        "phase": "metadata", "reason_code": reason, "method": "GET", "path": "/props",
        **({"http_status": status} if status is not None else {}),
    }
    assert r["cleanup_failure"] is None
    assert r["booking_id"] == h.id and r["generation"] == 1
    assert r["release_state"] == release
    assert r["lease_terminal_observed"] is (release == "released")
    expected_calls = ([('GET', '/props', None)] * 3
                      if kind == "control_timeout" else
                      [('GET', '/props', None)])
    assert h.closed == 1 and h.calls == expected_calls


@pytest.mark.parametrize("admission,reason,terminal,release", [
    ("booking_request_uncertain", "booking_request_uncertain", False, None),
    ("local_control_no_new_privileges", "local_control_no_new_privileges", False, None),
    ("booking_not_granted", "booking_not_granted", True, "denied"),
    ("booking_wait_elapsed", "booking_wait_elapsed", False, "draining"),
    ("opaque", "booking_unverified", False, None),
])
def test_admission_failure_reports_identity_without_repeating_request_or_release(
        monkeypatch, capsys, make_config, admission, reason, terminal, release):
    code, r, h, calls, out, rows = invoke(
        monkeypatch, capsys, make_config, admission=admission)
    assert code == 1 and not calls and out.out == ""
    assert len(rows) == 1 and r["command_exit_code"] is None
    assert r["failure"] == {"phase": "admission", "reason_code": reason}
    assert r["booking_id"] == h.id
    assert r["release_state"] == release and r["lease_terminal_observed"] is terminal
    assert not h.calls and h.closed == int(release is not None)


@pytest.mark.parametrize("release,code,terminal", [
    ("released", 0, True), ("expired", 0, True), ("cancelled", 0, True),
    ("draining", 3, False), ("unverified", 3, False),
])
def test_command_result_and_cleanup_are_separate(monkeypatch, capsys, make_config, release, code, terminal):
    actual, r, h, calls, out, rows = invoke(monkeypatch, capsys, make_config, release=release)
    assert actual == code and len(calls) == 1 and out.out == "fixture command output\n"
    assert len(rows) == 2 and rows[0]["live_context_limit"] == 16384
    assert r["command_exit_code"] == 0 and r["failure"] is None
    assert r["release_state"] == release and r["lease_terminal_observed"] is terminal
    assert h.closed == 1 and h.calls == [("GET", "/props", None)]


@pytest.mark.parametrize("command,expected,returned,reason", [
    (2, 2, 2, None),
    (RuntimeError("PRIVATE_DIAGNOSTIC"), 1, None, "command_effect_unverified"),
    (KeyboardInterrupt(), 130, None, "interrupted"),
    (SystemExit(2), 2, None, "command_effect_unverified"),
])
def test_command_failure_not_overwritten_by_pending_cleanup(
        monkeypatch, capsys, make_config, command, expected, returned, reason):
    code, r, h, calls, out, rows = invoke(
        monkeypatch, capsys, make_config, command=command, release="draining")
    assert code == expected and len(calls) == 1
    assert r["command_exit_code"] == returned
    assert r["failure"] == (None if reason is None else {"phase": "command", "reason_code": reason})
    assert r["release_state"] == "draining" and not r["lease_terminal_observed"]
    assert h.closed == 1 and h.calls == [("GET", "/props", None)]


def test_cleanup_exception_does_not_hide_primary_metadata_failure(monkeypatch, capsys, make_config):
    code, r, h, calls, out, rows = invoke(
        monkeypatch, capsys, make_config, metadata="timeout", release_error=True)
    assert code == 1 and not calls
    assert r["failure"]["reason_code"] == "transport_timeout"
    assert r["cleanup_failure"] == {"phase": "release", "reason_code": "booking_release_unverified"}
    assert r["release_state"] == "unverified" and not r["lease_terminal_observed"]
    assert h.closed == 1 and h.calls == [("GET", "/props", None)]


def test_completed_command_with_cleanup_exception_is_not_success(monkeypatch, capsys, make_config):
    code, r, h, calls, out, rows = invoke(
        monkeypatch, capsys, make_config, release_error=True)
    assert code == 3 and len(calls) == 1 and r["command_exit_code"] == 0
    assert r["failure"] is None
    assert r["cleanup_failure"] == {"phase": "release", "reason_code": "booking_release_unverified"}
    assert not r["lease_terminal_observed"] and h.closed == 1


def test_unbound_helper_row_is_not_reported_as_own_terminal_lease(monkeypatch, capsys, make_config):
    code, r, h, calls, out, rows = invoke(monkeypatch, capsys, make_config, mismatch=True)
    assert code == 1 and not calls
    assert r["failure"]["phase"] == "admission"
    assert r["booking_id"] is None and r["state"] is None and r["generation"] is None
    assert not r["lease_terminal_observed"] and h.closed == 1 and not h.calls


def test_config_refusal_never_constructs_helper(monkeypatch, capsys, make_config):
    code, r, h, calls, out, rows = invoke(monkeypatch, capsys, make_config, config_bad=True)
    assert code == 1 and h is None and not calls
    assert r["failure"] == {"phase": "configuration", "reason_code": "configuration_refused"}
    assert r["booking_id"] is None and r["state"] is None and r["release_state"] is None
    assert not r["lease_terminal_observed"] and len(rows) == 1
