"""One-request diagnostic evidence using the actual booked connection wrapper.

Only deterministic HTTP method fixtures are used. No sockets, real booking
credentials, existing session, or provider inference are accessible.
"""
from contextlib import contextmanager
from dataclasses import asdict
import http.client
import json
import subprocess

import pytest

from swaag.core_q4 import ALIAS, CoreQ4Transport, current_transport
from swaag.model import (
    LlamaCppClient, ModelGenerationWallTimeout,
    ModelInferenceEffectUncertainError,
)
from tests.test_core_q4 import FakeBooking, Reply, profile
from tests.test_agent_action_loop import FakeModelClient
from swaag.runtime import AgentRuntime

SECRET = "SYNTHETIC_PRIVATE_HELPER_DIAGNOSTIC"
PHASES = (
    "helper_started_seconds", "connection_factory_seconds",
    "request_started_seconds", "connect_started_seconds",
    "connect_returned_seconds", "request_returned_seconds",
    "response_wait_started_seconds", "headers_seconds",
    "helper_response_seconds",
)


def fixture(monkeypatch, scenario):
    """Match the installed helper's credential/factory/request/response order."""
    calls = []

    def interrupted():
        stream = current_transport()._stream
        assert stream._canceled.wait(4), "watcher failed to stop fixture"
        raise OSError(SECRET)

    class Socket:
        def shutdown(self, _how):
            calls.append("socket_shutdown")

    def connect(conn):
        calls.append("connect")
        if scenario == "connect_error":
            raise ConnectionRefusedError(SECRET)
        if scenario == "connect_deadline":
            interrupted()
        conn.sock = Socket()

    def request(conn, method, path, body=None, headers=None, **kwargs):
        assert method == "POST" and path == "/v1/chat/completions"
        assert headers == {"Authorization": "Bearer " + SECRET}
        assert json.loads(body)["model"] == ALIAS
        calls.append("request")
        conn.connect()
        if scenario == "write_error":
            raise BrokenPipeError(SECRET)

    class ReadFailure(Reply):
        def readline(self, *args):
            if scenario == "body_deadline":
                return interrupted()
            raise OSError(SECRET)

    def getresponse(conn):
        calls.append("getresponse")
        if scenario == "headers_error":
            raise TimeoutError(SECRET)
        if scenario == "headers_deadline":
            interrupted()
        if scenario == "refused_http":
            reply = Reply(b"private fixture response")
            reply.status = 503
            return reply
        if scenario in ("body_error", "body_deadline"):
            return ReadFailure(b"")
        return Reply(b"data: " + json.dumps({
            "choices": [{"index":0,"delta":{"content":"fixture"},"finish_reason":None}],
        }).encode() + b"\n\ndata: [DONE]\n\n")

    def close(conn):
        calls.append("close")

    monkeypatch.setattr(http.client.HTTPConnection, "connect", connect)
    monkeypatch.setattr(http.client.HTTPConnection, "request", request)
    monkeypatch.setattr(http.client.HTTPConnection, "getresponse", getresponse)
    monkeypatch.setattr(http.client.HTTPConnection, "close", close)

    class Booking(FakeBooking):
        def __init__(self, project, resident, **kwargs):
            super().__init__(project, resident, **kwargs)
            self.connection_factory = kwargs["connection_factory"]

        @contextmanager
        def response(self, path, body=None, *, method, timeout):
            assert path == "/v1/chat/completions" and method == "POST"
            self.calls.append((method, path, None))
            self.active_responses += 1
            conn = None
            try:
                calls.append("credential")
                if scenario == "helper_error":
                    raise RuntimeError("control_unverified") from subprocess.TimeoutExpired(
                        [SECRET], 1, output=SECRET,
                    )
                if scenario == "helper_deadline":
                    interrupted()
                conn = self.connection_factory("10.8.0.7", 14829, timeout)
                conn.request(method, path, body=body,
                             headers={"Authorization":"Bearer " + SECRET})
                response = conn.getresponse()
                if not 200 <= response.status < 300:
                    raise RuntimeError("service_http_" + str(response.status))
                yield response
            finally:
                if conn is not None:
                    conn.close()
                self.active_responses -= 1

    return Booking, calls


def assert_observation(observation, *, observed, status=None):
    assert observation is not None, "missing local transport phase evidence"
    row = asdict(observation) if not isinstance(observation, dict) else observation
    assert row["http_status"] == status
    values = []
    for field in PHASES:
        value = row[field]
        if field in observed:
            assert type(value) in (float,int) and 0 <= value <= row["elapsed_seconds"]
            values.append(value)
        else:
            assert value is None, (field, row)
    assert values == sorted(values)
    assert SECRET not in json.dumps(row)
    return row


@pytest.mark.parametrize("scenario,observed,status", [
    ("helper_error", PHASES[:1], None),
    ("connect_error", PHASES[:4], None),
    ("write_error", PHASES[:5], None),
    ("headers_error", PHASES[:7], None),
    ("refused_http", PHASES[:8], 503),
    ("body_error", PHASES, 200),
])
def test_failure_identifies_only_observed_local_transport_phase(make_config, monkeypatch, scenario, observed, status):
    Booking, calls = fixture(monkeypatch, scenario)
    cfg = profile(make_config)
    with CoreQ4Transport(factory=Booking) as t:
        with pytest.raises(ModelInferenceEffectUncertainError) as caught:
            LlamaCppClient(cfg).send_completion({
                "model":ALIAS, "messages":[{"role":"user","content":"fixture"}], "max_tokens":32,
            })
        failure = caught.value
        row = assert_observation(getattr(failure,"transport_observation",None),
                                 observed=observed, status=status)
        assert failure.network_request_sent == "unknown"
        assert SECRET not in str(failure)
        assert row["failure_kind"] is not None
        if scenario == "helper_error":
            assert row["failure_kind"] == "control_unverified"
            assert row["control_failure_kind"] == "subprocess_timeout"
        else:
            assert row["control_failure_kind"] is None
        assert len(t.booking.calls)==1 and t._stream is None
        assert not t.booking.active_responses
        assert calls.count("request") == int(scenario != "helper_error")
        assert calls.count("close") == int(scenario != "helper_error")
    assert t.booking.closed == 1


@pytest.mark.parametrize("scenario,observed,status", [
    ("helper_deadline", PHASES[:1], None),
    ("connect_deadline", PHASES[:4], None),
    ("headers_deadline", PHASES[:7], None),
    ("body_deadline", PHASES, 200),
])
def test_deadline_has_separate_snapshot_before_cleanup(make_config, monkeypatch, scenario, observed, status):
    Booking, calls = fixture(monkeypatch, scenario)
    cfg = profile(make_config)
    cfg.model.max_generation_wall_seconds = 1.0
    cfg.model.timeout_seconds = 4
    with CoreQ4Transport(factory=Booking) as t:
        with pytest.raises(ModelGenerationWallTimeout) as caught:
            LlamaCppClient(cfg).send_completion({
                "model":ALIAS, "messages":[{"role":"user","content":"fixture"}], "max_tokens":32,
            })
        error = caught.value
        snapshot = assert_observation(getattr(error,"transport_at_deadline",None),
                                      observed=observed,status=status)
        final = assert_observation(getattr(error,"transport_observation",None),
                                   observed=observed,status=status)
        assert snapshot["elapsed_seconds"] <= final["elapsed_seconds"]
        assert snapshot["failure_kind"] is None
        assert final["failure_kind"] is not None
        assert 1 <= error.observation.deadline_observed_seconds <= error.observation.failure_elapsed_seconds < 4
        assert error.network_request_sent == (True if scenario=="body_deadline" else "unknown")
        assert len(t.booking.calls)==1 and t._stream is None
        assert not t.booking.active_responses
    assert t.booking.closed==1


def test_success_does_not_invent_phases_or_expose_headers(make_config, monkeypatch):
    Booking,calls = fixture(monkeypatch,"success")
    cfg = profile(make_config)
    with CoreQ4Transport(factory=Booking) as t:
        completion = LlamaCppClient(cfg).send_completion({
            "model":ALIAS, "messages":[{"role":"user","content":"fixture"}], "max_tokens":32,
        })
        row = assert_observation(completion.raw_response.get("core_q4_transport_observation"),
                                 observed=PHASES,status=200)
        assert row["failure_kind"] is None and completion.text=="fixture"
        assert len(t.booking.calls)==1 and calls.count("request")==1
    # The existing synthetic helper does not exercise the native connection.
    # Its yielded response must not be used to fabricate socket phases.
    with CoreQ4Transport(factory=FakeBooking):
        completion = LlamaCppClient(cfg).send_completion({
            "model":ALIAS, "messages":[{"role":"user","content":"fixture"}],"max_tokens":32,
        })
        assert_observation(completion.raw_response.get("core_q4_transport_observation"),
                           observed=(PHASES[0],PHASES[-1]),status=200)


@pytest.mark.parametrize("scenario", ["helper_error", "headers_deadline"])
def test_original_failure_journal_preserves_new_evidence_without_replay(make_config, monkeypatch, tmp_path, scenario):
    Booking, calls = fixture(monkeypatch, scenario)
    cfg = profile(make_config)
    cfg.model.max_generation_wall_seconds = 1.0
    cfg.model.timeout_seconds = 4
    with CoreQ4Transport(factory=Booking) as t:
        with pytest.raises((ModelGenerationWallTimeout,ModelInferenceEffectUncertainError)) as caught:
            LlamaCppClient(cfg).send_completion({
                "model":ALIAS,"messages":[{"role":"user","content":"fixture"}],"max_tokens":32,
            })
        error = caught.value
        assert len(t.booking.calls)==1
    class OriginalFailedClient(FakeModelClient):
        def send_completion(self, payload, **kwargs):
            self.requests.append(payload)
            raise error
    normal = make_config(model__max_retries=4, model__context_limit=32000)
    normal.sessions.root = tmp_path/"sessions"
    normal.runtime.completion_evaluation_enabled = False
    client = OriginalFailedClient([])
    runtime = AgentRuntime(normal,model_client=client)
    state = runtime.create_or_load_session()
    with pytest.raises(type(error)):
        runtime.run_turn("Inspect a fixed source only.",session_id=state.session_id)
    rows = runtime.history.read_history(state.session_id)
    failed = [e.payload for e in rows if e.event_type=="model_call_failed"]
    assert len(client.requests)==len(failed)==1
    assert failed[0]["booked_transport_observation"]==asdict(error.transport_observation)
    if scenario=="headers_deadline":
        assert failed[0]["booked_transport_at_deadline"]==asdict(error.transport_at_deadline)
    else:
        assert "booked_transport_at_deadline" not in failed[0]
    assert failed[0]["model_http_request_sent"]=="unknown"
    assert failed[0]["automatic_retry_suppressed"] is True
    assert not [e for e in rows if e.event_type in ("model_response_received","tool_called","model_retry_scheduled")]


def test_response_returning_after_deadline_is_not_read(make_config, monkeypatch):
    Booking, calls = fixture(monkeypatch, "success")

    class LateReply(Reply):
        def readline(self, *args):
            calls.append("late_body_read")
            return super().readline(*args)

    def late_headers(conn):
        calls.append("getresponse")
        assert current_transport()._stream._canceled.wait(4)
        return LateReply(b"data: [DONE]\n\n")

    monkeypatch.setattr(http.client.HTTPConnection, "getresponse", late_headers)
    cfg = profile(make_config)
    cfg.model.max_generation_wall_seconds = 1.0
    cfg.model.timeout_seconds = 4
    with CoreQ4Transport(factory=Booking) as t:
        with pytest.raises(ModelGenerationWallTimeout) as caught:
            LlamaCppClient(cfg).send_completion({
                "model":ALIAS, "messages":[{"role":"user","content":"fixture"}],"max_tokens":32,
            })
        error = caught.value
        at = assert_observation(error.transport_at_deadline,observed=PHASES[:7])
        final = assert_observation(error.transport_observation,observed=PHASES,status=200)
        assert at["elapsed_seconds"] <= final["headers_seconds"]
        assert error.observation.response_headers_observed is True
        assert error.observation.content_fragments_observed == 0
        assert not error.observation.stream_terminator_observed
        assert "late_body_read" not in calls
        assert len(t.booking.calls)==1 and t._stream is None


def test_incomplete_stream_preserves_observed_connection_but_not_completion(make_config):
    from swaag.model import ModelStreamProtocolError
    cfg=profile(make_config)
    with CoreQ4Transport(factory=FakeBooking) as t:
        t.booking.done=False
        with pytest.raises(ModelStreamProtocolError,match="DONE") as caught:
            LlamaCppClient(cfg).send_completion({
                "model":ALIAS,"messages":[{"role":"user","content":"fixture"}],"max_tokens":32,
            })
        assert_observation(caught.value.transport_observation,
                           observed=(PHASES[0],PHASES[-1]),status=200)
        assert len(t.booking.calls)==1 and t._stream is None


@pytest.mark.parametrize("changes", [
    {"elapsed_seconds":float("nan")},
    {"helper_started_seconds":True},
    {"connection_factory_seconds":0.5},
    {"helper_started_seconds":0.8,"connection_factory_seconds":0.4},
    {"helper_started_seconds":0.1,"connection_factory_seconds":0.2,"connect_returned_seconds":0.3},
    {"http_status":200},
    {"failure_kind":SECRET},
    {"failure_kind":"control_unverified"},
    {"failure_kind":"other_unverified","control_failure_kind":"unclassified"},
])
def test_transport_observation_rejects_untyped_or_impossible_data(changes):
    from swaag.model import BookedGenerationTransportObservation
    with pytest.raises(ValueError):
        BookedGenerationTransportObservation(**{"elapsed_seconds":1.0,**changes})


def test_failure_journal_refuses_arbitrary_observation_dictionary():
    from swaag.model import booked_transport_failure_fields
    failure=ModelInferenceEffectUncertainError("fixture")
    failure.transport_observation={"private":SECRET}
    failure.transport_at_deadline={"private":SECRET}
    assert booked_transport_failure_fields(failure)=={}
