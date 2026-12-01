"""Model-free enrolled transport tests. The real helper is not called."""
from __future__ import annotations

import copy
from contextlib import contextmanager
import io
import json
from pathlib import Path

import pytest

from swaag.config import load_config
from swaag.core_q4 import ALIAS, BASE, PROJECT, RESOURCE, CoreQ4Transport, current_transport
from swaag.model import (
    LlamaCppClient,
    ContractSpec,
    ModelBackendSlotAdmissionError,
    ModelClientError,
    ModelInferenceEffectUncertainError,
    ModelStreamProtocolError,
)
from swaag.preemption import ModelCallPreempted


def profile(make_config):
    cfg = make_config()
    m = cfg.model
    m.base_url = BASE + "/v1"
    m.completion_endpoint = "/chat/completions"
    m.tokenize_endpoint = "/tokenize"
    m.profile_name = m.model_identity = ALIAS
    m.provider_name = "llama.cpp"
    m.api_key_env = ""
    m.core_q4_required = True
    m.context_limit = 16384
    m.remote_context_limit_fallback = 0
    m.cache_enabled = False
    m.max_retries = 0
    m.llama_cpp_idle_slot_wait_seconds = 0
    cfg.context.allow_estimate_fallback = False
    return cfg


class Reply(io.BytesIO):
    status = 200


class FakeBooking:
    def __init__(self, project, resident, **kwargs):
        assert project == PROJECT and resident == "q4"
        self.project = project
        self.resource = RESOURCE
        self.id = "bk_" + "1" * 32
        self.row = {"state": "active", "claims": {RESOURCE: "shared"}, "generation": 1}
        self.release_state = None
        self.calls = []
        self.entered = 0
        self.closed = 0
        self.active_responses = 0
        self.fail_path = None
        self.done = True
        self.capacity = 16384
        self.alias = ALIAS
        self.trim_messages = False
        self.rewrite_messages = False

    def __enter__(self):
        self.entered += 1
        return self

    def __exit__(self, *exc):
        assert not self.active_responses
        self.closed += 1
        self.release_state = "released"
        self.row["state"] = "released"

    @contextmanager
    def response(self, path, body=None, *, method, timeout):
        assert self.entered and not self.closed
        self.calls.append((method, path, json.loads(body) if body is not None else None))
        if self.fail_path == path:
            raise RuntimeError("synthetic transport refusal")
        self.active_responses += 1
        try:
            if path == "/props":
                raw = json.dumps({"model_alias": self.alias, "chat_template": "template",
                                  "default_generation_settings": {"n_ctx": self.capacity}}).encode()
            elif path == "/v1/models":
                raw = json.dumps({"data": [{"id": ALIAS, "context_length": 262144}]}).encode()
            elif path == "/apply-template":
                messages = json.loads(body)["messages"]
                content = [x["content"].strip() if self.trim_messages else x["content"]
                           for x in messages]
                if self.rewrite_messages:
                    content = [x.replace("prior action", "rewritten action") for x in content]
                raw = json.dumps({"prompt": "\n".join(content)}).encode()
            elif path == "/tokenize":
                raw = b'{"tokens":[1,2,3]}'
            elif path == "/v1/chat/completions":
                raw = b"".join(b"data: " + json.dumps(x).encode() + b"\n\n" for x in [
                    {"choices": [{"index": 0, "delta": {"content": json.dumps({"answer": 1})}, "finish_reason": None}]},
                    {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                    {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 5}},
                ])
                if self.done:
                    raw += b"data: [DONE]\n\n"
            else:
                raise AssertionError(path)
            yield Reply(raw)
        finally:
            self.active_responses -= 1


def test_packaged_profile_requires_explicit_scope():
    p = Path(__file__).resolve().parents[1] / "src/swaag/assets/core-q4.toml"
    cfg = load_config([p], env={})
    assert cfg.model.core_q4_required and not cfg.context.allow_estimate_fallback
    with pytest.raises(ModelBackendSlotAdmissionError, match="requires the enrolled"):
        LlamaCppClient(cfg)


def test_scoped_clients_share_exact_booking_and_actual_context(make_config, monkeypatch):
    cfg = profile(make_config)
    import swaag.model as model
    def no_legacy(*a, **k):
        raise AssertionError("Anonymous HTTP route attempted")
    monkeypatch.setattr(model.requests, "get", no_legacy)
    monkeypatch.setattr(model.requests, "post", no_legacy)
    t = CoreQ4Transport(factory=FakeBooking)
    with t:
        a, b = LlamaCppClient(cfg), LlamaCppClient(copy.deepcopy(cfg))
        assert a.booked_transport is b.booked_transport is t
        assert t.booking.entered == 1
        assert a.health()["model"] == ALIAS
        assert a.context_limit_resolution() == (16384, "booked_server_props:n_ctx")
        rendered = a.render_chat_prompt([{"role": "system", "content": "system"},
                                         {"role": "user", "content": "task"}])
        assert rendered["input_token_count"] == "3"
        assert rendered["tokenizer_context_limit"] == "16384"
        assert a.backend_activity()["supported"] is False
        r = b.send_completion({"model": ALIAS, "messages": [{"role":"user","content":"task"}],
                               "max_tokens": 32})
        assert json.loads(r.text) == {"answer": 1}
        assert r.raw_response["core_q4_booking"]["booking_id"] == t.booking.id
        assert r.prompt_tokens == 3 and r.completion_tokens == 5
    assert t.booking.closed == 1 and current_transport() is None
    assert t.evidence()["release_state"] == "released"


@pytest.mark.parametrize("attribute,value",[
    ("base_url","http://10.8.0.7:14835/v1"),
    ("profile_name","other"),
    ("core_q4_required",False),
    ("api_key_env","UNRELATED"),
    ("remote_context_limit_fallback",262144),
    ("cache_enabled",True),
    ("max_retries",1),
])
def test_reject_alternate_or_unbooked_scope_before_http(make_config, attribute, value):
    cfg = profile(make_config)
    with CoreQ4Transport(factory=FakeBooking) as t:
        setattr(cfg.model, attribute, value)
        with pytest.raises(ModelBackendSlotAdmissionError):
            LlamaCppClient(cfg)
        assert not t.booking.calls


def test_reject_routes_and_changed_live_alias(make_config):
    cfg = profile(make_config)
    with CoreQ4Transport(factory=FakeBooking) as t:
        client = LlamaCppClient(cfg)
        with pytest.raises(ModelBackendSlotAdmissionError):
            t.request(cfg,"GET",BASE + "/slots")
        with pytest.raises(ModelBackendSlotAdmissionError):
            client.send_completion({"model":"other","messages":[]})
        assert not t.booking.calls
        t.booking.alias = "different"
        with pytest.raises(ModelClientError, match="capacity or alias"):
            client.context_limit_resolution()
        cfg.communication.model_routes = {"worker":"http://10.8.0.7:14835/v1"}
        with pytest.raises(ModelBackendSlotAdmissionError):
            LlamaCppClient(cfg)


def test_tokenizer_failure_is_not_an_estimate(make_config):
    cfg = profile(make_config)
    with CoreQ4Transport(factory=FakeBooking) as t:
        client = LlamaCppClient(cfg)
        t.booking.fail_path = "/tokenize"
        with pytest.raises(ModelClientError, match="metadata"):
            client.render_chat_prompt([{"role":"user","content":"exact source"}])
        assert not any(path == "/v1/chat/completions" for _,path,_ in t.booking.calls)


def test_generation_failure_is_not_replayed(make_config):
    cfg = profile(make_config)
    with CoreQ4Transport(factory=FakeBooking) as t:
        t.booking.fail_path = "/v1/chat/completions"
        with pytest.raises(ModelInferenceEffectUncertainError):
            LlamaCppClient(cfg).send_completion({"model":ALIAS,"messages":[],"max_tokens":32})
        assert len(t.booking.calls) == 1
        assert t._stream is None


def test_missing_terminal_marker_is_not_a_completed_answer(make_config):
    cfg = profile(make_config)
    with CoreQ4Transport(factory=FakeBooking) as t:
        t.booking.done = False
        with pytest.raises(ModelStreamProtocolError, match="DONE"):
            LlamaCppClient(cfg).send_completion({"model":ALIAS,"messages":[],"max_tokens":32})
        assert len(t.booking.calls)==1 and t._stream is None


def test_canceled_before_open_never_uses_model(make_config):
    cfg=profile(make_config)
    with CoreQ4Transport(factory=FakeBooking) as t:
        with pytest.raises(ModelCallPreempted):
            LlamaCppClient(cfg).send_completion({"model":ALIAS,"messages":[]},
                                               cancel_check=lambda: True)
        assert not t.booking.calls and t._stream is None

def test_native_scalar_and_full_chat_counts_use_same_booked_tokenizer(make_config):
    cfg = profile(make_config)
    with CoreQ4Transport(factory=FakeBooking) as t:
        c = LlamaCppClient(cfg)
        assert c.tokenize("doctor probe") == 3
        assert c.tokenize_selection("selection fragment") == 3
        assert c.tokenize_output("plain output") == 3
        count = c.count_text("individual history fragment")
        assert count.exact and count.tokens == 3
        assert count.strategy == "booked_llama_cpp_scalar"
        assert len(t.booking.calls) == 4
        assert all(path == "/tokenize" and data["add_special"] is False
                   for method, path, data in t.booking.calls)
        t.booking.fail_path = "/tokenize"
        with pytest.raises(ModelClientError):
            c.count_text("unavailable exact count")
        assert not any(path == "/v1/chat/completions" for _, path, _ in t.booking.calls)

def test_booked_boundary_encoding_preserves_roles_and_exact_content(make_config):
    cfg = profile(make_config)
    messages = [
        {"role": "system", "content": "unchanged"},
        {"role": "user", "content": "request\n"},
        {"role": "assistant", "content": "  prior action\n\n"},
        {"role": "user", "content": "quoted tool evidence\n"},
    ]
    original = copy.deepcopy(messages)
    contract = ContractSpec(name="probe", mode="json_schema", json_schema={
        "type": "object", "properties": {"answer": {"type": "integer"}},
        "required": ["answer"], "additionalProperties": False,
    })
    with CoreQ4Transport(factory=FakeBooking) as t:
        t.booking.trim_messages = True
        c = LlamaCppClient(cfg)
        rendered = c.render_chat_prompt(messages)
        assert rendered["booked_message_encoding"] == "lossless_boundary_envelope_v1"
        assert rendered["input_token_count"] == "3"
        assert rendered["prompt_serialization_exact"] == "false"
        offsets = json.loads(rendered["message_content_offsets"])
        for message, offset in zip(messages, offsets, strict=True):
            assert rendered["prompt"][offset["start"]:offset["end"]] == message["content"]
        wire = next(data["messages"] for _, path, data in t.booking.calls if path == "/apply-template")
        assert [x["role"] for x in wire] == [x["role"] for x in messages]
        assert wire[0] == messages[0]
        for encoded, source in zip(wire[1:], messages[1:], strict=True):
            assert encoded["content"] == "<swaag-message-content>\n" + source["content"] + "\n</swaag-message-content>"
        request = c.build_completion_request(rendered["prompt"], max_tokens=32,
                                             contract=contract, messages=messages)
        assert request["messages"] == wire
        c.send_completion(request)
        actual = next(data["messages"] for _, path, data in t.booking.calls if path == "/v1/chat/completions")
        assert actual == wire
        assert messages == original
        t.booking.rewrite_messages = True
        with pytest.raises(ModelClientError, match="did not preserve"):
            c.render_chat_prompt(messages)
        assert len([1 for _, path, _ in t.booking.calls if path == "/v1/chat/completions"]) == 1

def test_unbooked_boundary_encoding_does_not_change_messages(make_config):
    c = LlamaCppClient(make_config())
    original = [{"role": "assistant", "content": "  historical content\n"}]
    assert c._booked_chat_messages(original) == original
