"""Sanitized local RPC observation; no real network or credential request."""
from contextlib import contextmanager
import json
import subprocess
import traceback

import pytest

from swaag.core_q4 import CoreQ4Transport, current_transport
from swaag.model import LlamaCppClient, MetadataControlObservation, ModelQ4MetadataError
from tests.test_core_q4 import FakeBooking, profile


@pytest.mark.parametrize("cause,kind", [
    (None, "unclassified"),
    (subprocess.TimeoutExpired(["PRIVATE_CONTROL_ARGV"], 35, output=b"PRIVATE_OUTPUT",
                               stderr=b"PRIVATE_STDERR"), "subprocess_timeout"),
    (json.JSONDecodeError("PRIVATE_ERROR", "PRIVATE_RESPONSE", 0), "response_json_invalid"),
    (UnicodeDecodeError("utf-8", b"\xff", 0, 1, "PRIVATE_ENCODING"), "response_encoding_invalid"),
    (PermissionError("PRIVATE_PATH"), "os_error"),
    (subprocess.SubprocessError("PRIVATE_SUBPROCESS"), "subprocess_error"),
    (ValueError("PRIVATE_VALUE"), "value_or_type_error"),
    (RuntimeError("PRIVATE_UNKNOWN"), "unclassified"),
])
def test_control_observation_uses_only_explicit_cause_type(make_config, cause, kind):
    class ControlFailure(FakeBooking):
        @contextmanager
        def response(self, path, body=None, *, method, timeout):
            self.calls.append((method, path, body))
            if cause is not None:
                raise RuntimeError("control_unverified") from cause
            raise RuntimeError("control_unverified")
            yield  # pragma: no cover

    with CoreQ4Transport(factory=ControlFailure) as t:
        with pytest.raises(ModelQ4MetadataError) as caught:
            LlamaCppClient(profile(make_config)).context_limit_resolution()
        e = caught.value
        assert e.reason_code == "control_unverified" and e.http_status is None
        assert e.control_observation.failure_kind == kind
        assert e.control_observation.transport_elapsed_seconds >= 0
        assert "PRIVATE_" not in "".join(traceback.format_exception(e))
        assert not hasattr(e, "network_request_sent")
        assert t.booking.calls == [("GET", "/props", None)] * 3
    assert t.booking.closed == 1 and current_transport() is None


@pytest.mark.parametrize("bad", [True, -1, float("nan"), float("inf"), "1", None])
def test_control_observation_rejects_nonfinite_or_untyped_elapsed(bad):
    with pytest.raises(ValueError):
        MetadataControlObservation("unclassified", bad)


def test_control_observation_rejects_unrecognized_kind_and_wrong_error_reason():
    for bad in ("PRIVATE_DIAGNOSTIC", [], {}, None):
        with pytest.raises(ValueError):
            MetadataControlObservation(bad, 1.0)
    with pytest.raises(ValueError):
        ModelQ4MetadataError(method="GET", path="/props", reason_code="service_http_refused",
                             control_observation=MetadataControlObservation("unclassified", 1.0))

def test_control_elapsed_is_measured_around_helper_attempt(make_config, monkeypatch):
    from types import SimpleNamespace
    import swaag.core_q4 as core

    class ControlFailure(FakeBooking):
        @contextmanager
        def response(self, path, body=None, *, method, timeout):
            self.calls.append((method, path, body))
            raise RuntimeError("control_unverified")
            yield  # pragma: no cover

    cfg = profile(make_config)
    with CoreQ4Transport(factory=ControlFailure) as t:
        clock = iter((12.0, 12.5, 13.5, 14.375))
        monkeypatch.setattr(core, "time", SimpleNamespace(monotonic=lambda: next(clock)))
        with pytest.raises(ModelQ4MetadataError) as caught:
            t.request(cfg, "GET", core.BASE + "/props")
        assert caught.value.control_observation.transport_elapsed_seconds == 2.375
        assert t.booking.calls == [("GET", "/props", None)] * 3


@pytest.mark.parametrize("bad", ["PRIVATE_DIAGNOSTIC", [], {}, True, 1])
def test_control_phase_must_be_allowlisted(bad):
    from swaag.model import BookedGenerationTransportObservation
    with pytest.raises(ValueError):
        MetadataControlObservation("unclassified", 1.0, control_phase=bad)
    with pytest.raises(ValueError):
        BookedGenerationTransportObservation(
            elapsed_seconds=1.0, failure_kind="control_unverified",
            control_failure_kind="unclassified", control_phase=bad)
    with pytest.raises(ValueError):
        BookedGenerationTransportObservation(
            elapsed_seconds=1.0, control_phase="credential_issuance")
