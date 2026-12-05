"""Actual booked transport lifecycle with deterministic non-network faults."""
from contextlib import contextmanager
from dataclasses import asdict
import json

import pytest

from swaag.core_q4 import ALIAS, CoreQ4Transport, current_transport
from swaag.model import (GenerationDeadlineObservation, LlamaCppClient,
                         ModelGenerationWallTimeout, model_service_unavailable)
from swaag.runtime import AgentRuntime
from tests.test_core_q4 import FakeBooking, Reply, profile
from tests.test_agent_action_loop import FakeModelClient


@pytest.mark.parametrize("phase", ["opening", "silent_body", "keepalive", "partial_body"])
def test_booked_deadline_records_only_observed_effects(make_config, phase):
    class DeadlineBooking(FakeBooking):
        @contextmanager
        def response(self, path, body=None, *, method, timeout):
            assert path == "/v1/chat/completions"
            assert self.entered and not self.closed
            self.calls.append((method, path, json.loads(body)))
            self.active_responses += 1
            stream = current_transport()._stream

            def stopped():
                assert stream._canceled.wait(4.0), "absolute watcher did not interrupt"
                raise OSError("private transport diagnostic")

            class StalledReply(Reply):
                def readline(self, *args):
                    line = super().readline(*args)
                    return line if line else stopped()

            try:
                if phase == "opening":
                    stopped()
                raw = b""
                if phase == "keepalive":
                    raw = b": keepalive\n\n"
                elif phase == "partial_body":
                    raw = b"data: " + json.dumps({
                        "choices": [{"index": 0, "delta": {"content": "uncommitted"}, "finish_reason": None}],
                        "usage": {"prompt_tokens": 23, "completion_tokens": 2},
                    }).encode() + b"\n\n"
                yield StalledReply(raw)
            finally:
                self.active_responses -= 1

    cfg = profile(make_config)
    cfg.model.max_generation_wall_seconds = 1.0
    cfg.model.timeout_seconds = 4
    with CoreQ4Transport(factory=DeadlineBooking) as t:
        with pytest.raises(ModelGenerationWallTimeout, match="absolute 1.0s wall deadline") as caught:
            LlamaCppClient(cfg).send_completion({
                "model": ALIAS, "messages": [{"role": "user", "content": "fixture"}], "max_tokens": 32,
            })
        failure = caught.value
        obs = failure.observation
        assert isinstance(obs, GenerationDeadlineObservation)
        assert failure.network_request_sent is True if phase != "opening" else failure.network_request_sent == "unknown"
        assert not model_service_unavailable(failure)
        assert obs.configured_seconds == 1
        assert 1 <= obs.deadline_observed_seconds <= obs.failure_elapsed_seconds < 4
        assert obs.response_headers_observed is (phase != "opening")
        assert obs.content_fragments_observed == int(phase == "partial_body")
        assert (obs.first_content_seconds is not None) is (phase == "partial_body")
        assert obs.first_native_fragment_seconds is None
        assert obs.backend_prompt_tokens_observed == (23 if phase == "partial_body" else None)
        assert obs.backend_completion_tokens_observed == (2 if phase == "partial_body" else None)
        assert obs.stream_terminator_observed is False
        assert "private transport diagnostic" not in str(failure)
        assert "uncommitted" not in json.dumps(asdict(obs))
        assert len(t.booking.calls) == 1 and t._stream is None
        assert not t.booking.active_responses
    assert t.booking.closed == 1


@pytest.mark.parametrize("headers", [False, True])
def test_deadline_history_preserves_unknown_or_observed_dispatch(make_config, tmp_path, headers):
    observation = GenerationDeadlineObservation(
        configured_seconds=2.0, deadline_observed_seconds=2.025, failure_elapsed_seconds=2.04,
        response_headers_observed=headers, content_fragments_observed=0, first_content_seconds=None,
        first_native_fragment_seconds=None, backend_prompt_tokens_observed=None,
        backend_completion_tokens_observed=None, stream_terminator_observed=False,
    )

    class DeadlineClient(FakeModelClient):
        def send_completion(self, payload, **kwargs):
            self.requests.append(payload)
            raise ModelGenerationWallTimeout("generation deadline", observation=observation)

    cfg = make_config(model__max_retries=4, model__context_limit=32000)
    cfg.sessions.root = tmp_path / "sessions"
    cfg.runtime.completion_evaluation_enabled = False
    model = DeadlineClient([])
    runtime = AgentRuntime(cfg, model_client=model)
    state = runtime.create_or_load_session()
    with pytest.raises(ModelGenerationWallTimeout):
        runtime.run_turn("Inspect a fixed source only.", session_id=state.session_id)
    rows = runtime.history.read_history(state.session_id)
    failed = [e.payload for e in rows if e.event_type == "model_call_failed"]
    assert len(model.requests) == len(failed) == 1
    assert failed[0]["model_http_request_sent"] == (True if headers else "unknown")
    assert failed[0]["deadline_observation"] == asdict(observation)
    assert failed[0]["completion_result_verified"] is False
    assert failed[0]["automatic_retry_suppressed"] is True
    assert not [e for e in rows if e.event_type in ("model_response_received", "tool_called", "model_retry_scheduled")]
