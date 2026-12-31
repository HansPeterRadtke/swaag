"""Model-free enrolled transport tests. The real helper is not called."""
from __future__ import annotations

import copy
from contextlib import contextmanager
import io
import json
import re
import subprocess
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
    assert cfg.tools.allow_side_effect_tools is True
    with pytest.raises(ModelBackendSlotAdmissionError, match="requires the enrolled"):
        LlamaCppClient(cfg)


def test_context_limit_is_cached_for_one_verified_booking(make_config):
    cfg = profile(make_config)
    t = CoreQ4Transport(factory=FakeBooking)
    with t:
        client = LlamaCppClient(cfg)
        assert client.context_limit_resolution() == (16384, "booked_server_props:n_ctx")
        before = len([call for call in t.booking.calls if call[1] == "/props"])
        t.booking.fail_path = "/props"
        assert client.context_limit_resolution() == (16384, "booked_server_props:n_ctx")
        after = len([call for call in t.booking.calls if call[1] == "/props"])
        assert before == 1 and after == 1


def test_cli_read_only_release_reconciliation_observes_terminal_state_without_releasing_again():
    class DrainingBooking(FakeBooking):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.key = "swaag-reconciliation-test"
            self.row.update({"id": self.id, "project": self.project, "request_key": self.key})
            self.rpc_calls = []
        def __exit__(self, *exc):
            self.closed += 1
            self.row["state"] = "draining"
            self.release_state = "draining"
        def rpc(self, op, args):
            self.rpc_calls.append((op, args))
            return {**self.row, "state": "released"}
        def _checked(self, row):
            assert row["id"] == self.id and row["project"] == self.project
            assert row["request_key"] == self.key
            return row

    t = CoreQ4Transport(factory=DrainingBooking, request_key="swaag-reconciliation-test")
    with t:
        pass
    assert t.cli_booking_observation()["release_state"] == "draining"
    observed = t.reconcile_terminal_release(timeout_seconds=0)
    assert observed["lease_terminal_observed"]
    assert observed["state"] == observed["release_state"] == "released"
    assert t.booking.rpc_calls == [("get", {"booking_id": t.booking.id})]
    assert t.booking.closed == 1


def test_cli_reconciliation_waits_for_delayed_native_quiescence_without_releasing_again():
    class DelayedBooking(FakeBooking):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.key = "swaag-delayed-release-test"
            self.row.update(id=self.id, project=self.project, request_key=self.key)
            self.read_count = 0
        def __exit__(self, *exc):
            self.closed += 1
            self.row["state"] = self.release_state = "draining"
        def rpc(self, op, args):
            assert op == "get" and args == {"booking_id": self.id}
            self.read_count += 1
            return {**self.row, "state": "released" if self.read_count == 15 else "draining"}
        def _checked(self, row):
            return row

    t = CoreQ4Transport(factory=DelayedBooking, request_key="swaag-delayed-release-test")
    with t:
        pass
    # Simulate the native quiescence monitor taking longer than the old
    # twelve-second read-only reconciliation window; no real sleeping.
    observed = t.reconcile_terminal_release(sleep=lambda _: None)
    assert observed["lease_terminal_observed"]
    assert t.booking.read_count == 15
    assert t.booking.closed == 1


def test_cli_reconciliation_never_retries_uncertain_release():
    class UnverifiedBooking(FakeBooking):
        def __exit__(self, *exc):
            self.release_state = "unverified"
            self.row["state"] = "draining"
            self.closed += 1
    t = CoreQ4Transport(factory=UnverifiedBooking)
    with t:
        pass
    assert not t.reconcile_terminal_release(timeout_seconds=0)["lease_terminal_observed"]
    assert t.booking.closed == 1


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
        with pytest.raises(ModelClientError, match="metadata_model_alias_unverified"):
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

@pytest.mark.parametrize("cancel_source", ["callback", "shutdown"])
def test_cancellation_while_waiting_for_booking_lock_never_starts_helper(make_config, cancel_source):
    import threading
    entered_start = threading.Event()
    cancellation = threading.Event()
    outcomes = []

    class ContendedTransport(CoreQ4Transport):
        def _start(self, stream):
            entered_start.set()
            return super()._start(stream)

    cfg = profile(make_config)
    with ContendedTransport(factory=FakeBooking) as t:
        stream = t.stream(cfg, BASE + "/v1/chat/completions",
                          {"model": ALIAS, "messages": [], "max_tokens": 32},
                          timeout=5, cancel_check=cancellation.is_set)

        def run():
            try:
                stream.open()
                outcomes.append("opened")
            except BaseException as exc:
                outcomes.append(exc)
            finally:
                stream.close()

        thread = threading.Thread(target=run)
        with t._lock:
            thread.start()
            assert entered_start.wait(5)
            if cancel_source == "callback":
                cancellation.set()
            else:
                stream.shutdown()
        thread.join(5)
        assert not thread.is_alive()
        assert len(outcomes) == 1 and isinstance(outcomes[0], ModelCallPreempted)
        assert t.booking.calls == [] and t._stream is None
        assert stream.observation().helper_started_seconds is None


@pytest.mark.parametrize("boundary", ["before_factory", "before_request"])
def test_cancellation_after_credential_prevents_unsent_http_request(make_config, monkeypatch, boundary):
    import http.client
    import threading
    canceled = threading.Event()
    observed = []

    def forbidden_request(*args, **kwargs):
        observed.append("http_request_attempt")
        raise AssertionError("A canceled original must not call HTTP request")

    monkeypatch.setattr(http.client.HTTPConnection, "request", forbidden_request)

    class CancelDuringHelper(FakeBooking):
        def __init__(self, project, resident, **kwargs):
            super().__init__(project, resident, **kwargs)
            self.factory = kwargs["connection_factory"]

        @contextmanager
        def response(self, path, body=None, *, method, timeout):
            assert path == "/v1/chat/completions"
            self.calls.append((method, path, None))
            observed.append("credential_returned")
            conn = None
            try:
                if boundary == "before_factory":
                    canceled.set()
                conn = self.factory("10.8.0.7", 14829, timeout)
                observed.append("factory_returned")
                if boundary == "before_request":
                    canceled.set()
                conn.request(method, path, body=body)
                raise AssertionError("unreachable generation response")
                yield
            finally:
                if conn is not None:
                    conn.close()

    cfg = profile(make_config)
    with CoreQ4Transport(factory=CancelDuringHelper) as t:
        stream = t.stream(cfg, BASE + "/v1/chat/completions",
                          {"model": ALIAS, "messages": [], "max_tokens": 32},
                          timeout=5, cancel_check=canceled.is_set)
        try:
            with pytest.raises(ModelCallPreempted):
                stream.open()
            assert observed == (["credential_returned"] if boundary == "before_factory"
                                else ["credential_returned", "factory_returned"])
            observation = stream.observation()
            assert observation.request_started_seconds is None
            assert observation.connect_started_seconds is None
            assert observation.headers_seconds is None
            if boundary == "before_factory":
                assert observation.connection_factory_seconds is None
            assert len(t.booking.calls) == 1 and t._stream is None
        finally:
            stream.close()


def test_metadata_waiter_rechecks_scope_after_lock(make_config):
    import threading
    path_validated = threading.Event()
    outcomes = []

    class ContendedTransport(CoreQ4Transport):
        def _path(self, *args, **kwargs):
            path = super()._path(*args, **kwargs)
            path_validated.set()
            return path

    cfg = profile(make_config)
    t = ContendedTransport(factory=FakeBooking)
    t.__enter__()

    def run():
        try:
            outcomes.append(t.request(cfg, "GET", BASE + "/props"))
        except BaseException as exc:
            outcomes.append(exc)

    thread = threading.Thread(target=run)
    try:
        with t._lock:
            thread.start()
            assert path_validated.wait(5)
            t.__exit__(None, None, None)
        thread.join(5)
        assert not thread.is_alive()
        assert len(outcomes) == 1 and isinstance(outcomes[0], ModelBackendSlotAdmissionError)
        assert not t.booking.calls
    finally:
        if current_transport() is t:
            t.__exit__(None, None, None)


class _BundleFixtureHelper(FakeBooking):
    """Portable fixture for the existing get/credential/response helper contract."""

    def __init__(self, project, resident, **kw):
        super().__init__(project, resident, **kw)
        self.id = None
        self.row = None
        self.key = kw["request_key"]
        self.args = None
        self.clock = lambda: 100.0
        self.rpc_calls = []
        self.remote = {
            "id": "bk_" + "b" * 32, "project": PROJECT, "request_key": self.key,
            "state": "active", "desired": 1, "generation": 2, "end_at": 200.0,
            "preemptible": 0, "blockers": [],
            "claims": {"nitro/managed-jobs": "shared", RESOURCE: "shared"},
            "spec": {"options": [{"nitro/managed-jobs": "shared", RESOURCE: "shared"}],
                     "preemptible": False},
        }
        self.after_credential = None

    def rpc(self, op, args):
        self.rpc_calls.append((op, dict(args)))
        if op == "get":
            assert args == {"booking_id": "bk_" + "b" * 32}
            return copy.deepcopy(self.remote)
        if op == "credential":
            assert args == {"booking_id": self.remote["id"], "resource": RESOURCE}
            if self.after_credential:
                self.after_credential(self.remote)
            return {"credential": "PRIVATE_SYNTHETIC_CREDENTIAL"}
        raise AssertionError("Child may never request/release or modify a parent booking")

    def credential(self):
        assert self.row["state"] == "active" and self.clock() < self.args["end_at"]
        return self.rpc("credential", {"booking_id": self.id, "resource": self.resource})["credential"]

    @contextmanager
    def response(self, path, body=None, *, method, timeout):
        assert self.credential() == "PRIVATE_SYNTHETIC_CREDENTIAL"
        with super().response(path, body, method=method, timeout=timeout) as response:
            yield response


def _bundle_binding():
    from swaag.core_q4 import ManagedBundleBinding
    return ManagedBundleBinding("bk_" + "b" * 32, "distinct-managed-job", 2)


def test_managed_bundle_uses_existing_generation_and_parent_owns_release(make_config):
    cfg = profile(make_config)
    binding = _bundle_binding()
    t = CoreQ4Transport(factory=_BundleFixtureHelper, managed_bundle=binding)
    with t:
        assert t.evidence()["booking_lifecycle"] == "parent_owned_managed_bundle"
        assert isinstance(t.evidence()["admission_elapsed_seconds"], float)
        assert not t.evidence()["local_detached"]
        assert LlamaCppClient(cfg).context_limit_resolution()[0] == 16384
        assert [x[0] for x in t.booking.rpc_calls] == ["get", "get", "credential", "get"]
        assert len(t.booking.calls) == 1
        assert t.booking.remote["state"] == "active"
    receipt = t.cli_booking_observation()
    assert receipt["booking_id"] == binding.booking_id and receipt["generation"] == 2
    assert receipt["local_detached"] and receipt["release_state"] is None
    assert not receipt["lease_terminal_observed"]
    assert t.booking.remote["state"] == "active" and t.booking.closed == 0
    assert "PRIVATE_SYNTHETIC_CREDENTIAL" not in json.dumps(receipt)
    with pytest.raises(RuntimeError, match="active_booking_required"):
        t.booking.credential()
    assert [x[0] for x in t.booking.rpc_calls] == ["get", "get", "credential", "get"]


@pytest.mark.parametrize("changes", [
    {"project": "another-project"},
    {"request_key": "different-key"},
    {"id": "bk_" + "a" * 32},
    {"generation": 3},
    {"generation": True},
    {"state": "denied"},
    {"state": "suspended"},
    {"desired": 0},
    {"claims": {RESOURCE: "shared"}},
    {"claims": {RESOURCE: "exclusive", "nitro/managed-jobs": "shared"}},
    {"claims": {RESOURCE: "shared", "nitro/managed-jobs": "shared", "thor": "exclusive"}},
    {"spec": {"options": [{RESOURCE: "shared"}], "preemptible": False}},
    {"spec": {"options": [{"nitro/managed-jobs": "shared", RESOURCE: "shared"}],
              "preemptible": True}},
    {"preemptible": 1},
    {"end_at": 99.0},
    {"end_at": float("inf")},
    {"blockers": [{"reason": "unavailable"}]},
    {"resource_withdrawals": [{"resource": RESOURCE, "message": "withdrawn"}]},
])
def test_managed_bundle_refuses_unverified_parent_without_request_or_release(make_config, changes):
    class BadBundle(_BundleFixtureHelper):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.remote.update(changes)

    t = CoreQ4Transport(factory=BadBundle, managed_bundle=_bundle_binding())
    with pytest.raises(RuntimeError, match="managed_bundle_binding_unverified"):
        t.__enter__()
    assert current_transport() is None
    assert [x[0] for x in t.booking.rpc_calls] == ["get"]
    assert not t.booking.calls and not t.cli_booking_observation()["lease_terminal_observed"]


@pytest.mark.parametrize("change", ["before_credential", "after_credential"])
def test_managed_bundle_generation_change_blocks_http_without_replay(make_config, change):
    cfg = profile(make_config)
    t = CoreQ4Transport(factory=_BundleFixtureHelper, managed_bundle=_bundle_binding())
    with t:
        if change == "before_credential":
            t.booking.remote["generation"] = 3
        else:
            t.booking.after_credential = lambda row: row.update(generation=3)
        with pytest.raises(ModelClientError, match="managed_bundle_binding_unverified"):
            LlamaCppClient(cfg).context_limit_resolution()
        assert not t.booking.calls
        # The local attachment is fenced even if a later read would look
        # healthy. No fresh credential, request or release is attempted.
        t.booking.remote["generation"] = 2
        t.booking.after_credential = None
        before = list(t.booking.rpc_calls)
        with pytest.raises(ModelClientError, match="active_booking_required"):
            LlamaCppClient(cfg).context_limit_resolution()
        assert t.booking.rpc_calls == before
    assert not any(op in ("request", "release") for op, _ in t.booking.rpc_calls)
    assert sum(op == "credential" for op, _ in t.booking.rpc_calls) == int(change == "after_credential")


@pytest.mark.parametrize("fail_at,phase", [
    (2, "binding_before_credential"),
    (3, "credential_issuance"),
    (4, "binding_after_credential"),
])
@pytest.mark.parametrize("request_kind", ["metadata", "generation"])
@pytest.mark.parametrize("timed_out", [False, True])
def test_managed_bundle_control_failure_identifies_local_phase_without_retry(
        make_config, fail_at, phase, request_kind, timed_out):
    import subprocess
    import traceback
    from dataclasses import asdict
    from swaag.model import ModelQ4MetadataError, ModelInferenceEffectUncertainError

    class FailingBundle(_BundleFixtureHelper):
        def rpc(self, op, args):
            if len(self.rpc_calls) + 1 == fail_at:
                self.rpc_calls.append((op, dict(args)))
                if timed_out:
                    raise RuntimeError("control_unverified") from subprocess.TimeoutExpired(
                        ["PRIVATE_ARGV"], 35, output=b"PRIVATE_OUTPUT", stderr=b"PRIVATE_STDERR")
                raise RuntimeError("control_unverified")
            return super().rpc(op, args)

    cfg = profile(make_config)
    t = CoreQ4Transport(factory=FailingBundle, managed_bundle=_bundle_binding())
    with t:
        if request_kind == "metadata":
            with pytest.raises(ModelQ4MetadataError) as caught:
                LlamaCppClient(cfg).context_limit_resolution()
            observation = caught.value.control_observation
            assert caught.value.reason_code == "control_unverified"
            assert observation.failure_kind == ("subprocess_timeout" if timed_out else "unclassified")
        else:
            stream = t.stream(cfg, BASE + "/v1/chat/completions", {"model": ALIAS}, timeout=60)
            with pytest.raises(ModelInferenceEffectUncertainError) as caught:
                stream.open()
            observation = caught.value.transport_observation
            assert observation.failure_kind == "control_unverified"
            assert observation.control_failure_kind == ("subprocess_timeout" if timed_out else "unclassified")
            assert observation.connection_factory_seconds is None
            assert observation.request_started_seconds is None
        assert observation.control_phase == phase
        assert "PRIVATE_" not in json.dumps(asdict(observation))
        assert "PRIVATE_" not in "".join(traceback.format_exception(caught.value))
        assert len(t.booking.rpc_calls) == fail_at and not t.booking.calls
        before = list(t.booking.rpc_calls)
        # A detached attachment is not fresh permission. No retry or release.
        with pytest.raises(ModelQ4MetadataError, match="active_booking_required"):
            LlamaCppClient(cfg).context_limit_resolution()
        assert t.booking.rpc_calls == before
    assert t.booking.closed == 0
    assert not any(op in ("request", "release") for op, _ in t.booking.rpc_calls)
    assert t.cli_booking_observation()["local_detached"]


def test_managed_bundle_binding_is_explicit_and_never_implicit_fallback():
    from swaag.core_q4 import ManagedBundleBinding
    with pytest.raises(ValueError):
        ManagedBundleBinding("invalid", "key", 1)
    with pytest.raises(ValueError):
        ManagedBundleBinding("bk_" + "b" * 32, "key", False)
    with pytest.raises(ValueError):
        ManagedBundleBinding("bk_" + "b" * 32, "key", 0)
    with pytest.raises(ValueError):
        CoreQ4Transport(managed_bundle=_bundle_binding(), request_key="wrong")
    with pytest.raises(ValueError):
        CoreQ4Transport(managed_bundle={"booking_id": "bk_" + "b" * 32})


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
        with pytest.raises(ModelClientError, match="metadata_message_content_changed"):
            c.render_chat_prompt(messages)
        assert len([1 for _, path, _ in t.booking.calls if path == "/v1/chat/completions"]) == 1

def test_unbooked_boundary_encoding_does_not_change_messages(make_config):
    c = LlamaCppClient(make_config())
    original = [{"role": "assistant", "content": "  historical content\n"}]
    assert c._booked_chat_messages(original) == original


def test_cli_failure_preserves_sanitized_apply_template_control_observation(make_config):
    from swaag.model import MetadataControlObservation, ModelQ4MetadataError
    from swaag.core_q4 import _cli_failure

    error = ModelQ4MetadataError(
        method="POST", path="/apply-template", reason_code="control_unverified",
        control_observation=MetadataControlObservation(
            "subprocess_timeout", 1.25, control_phase="credential_issuance"),
    )
    failure = _cli_failure("metadata", error)
    assert failure["method"] == "POST" and failure["path"] == "/apply-template"
    assert failure["reason_code"] == "control_unverified"
    assert failure["control_observation"] == {
        "failure_kind": "subprocess_timeout",
        "transport_elapsed_seconds": 1.25,
        "control_phase": "credential_issuance",
    }
    assert "PRIVATE" not in str(failure)


@pytest.mark.parametrize("reason,cause,expected,status",[
    ("service_http_403",None,"service_http_refused",403),
    ("service_http_503",None,"service_http_refused",503),
    ("active_booking_required",None,"active_booking_required",None),
    ("service_credential_unverified",None,"service_credential_unverified",None),
    ("control_unverified",None,"control_unverified",None),
    ("service_response_unverified",TimeoutError("private diagnostic detail"),"transport_timeout",None),
    ("service_response_unverified",ConnectionRefusedError("private diagnostic detail"),"transport_connection_refused",None),
    ("service_response_unverified",None,"service_response_unverified",None),
    ("service_http_403 private diagnostic detail",None,"metadata_unverified",None),
    ("private diagnostic detail",None,"metadata_unverified",None),
])
def test_booked_metadata_failure_diagnostics_are_safe_and_no_generation_follows(
        make_config, reason, cause, expected, status):
    from swaag.model import ModelQ4MetadataError
    import traceback

    class FailureBooking(FakeBooking):
        @contextmanager
        def response(self,path,body=None,*,method,timeout):
            self.calls.append((method,path,None))
            if cause is not None:
                raise RuntimeError(reason) from cause
            raise RuntimeError(reason)
            yield  # pragma: no cover

    cfg=profile(make_config)
    with CoreQ4Transport(factory=FailureBooking) as t:
        with pytest.raises(ModelQ4MetadataError) as error:
            LlamaCppClient(cfg).context_limit_resolution()
        e=error.value
        assert (e.method,e.path,e.reason_code,e.http_status)==("GET","/props",expected,status)
        assert "private diagnostic detail" not in "".join(traceback.format_exception(e))
        assert not hasattr(e,"network_request_sent")  # Not an inference-effect verdict.
        if reason == "control_unverified":
            assert e.control_observation.failure_kind == "unclassified"
            assert e.control_observation.transport_elapsed_seconds >= 0
        else:
            assert e.control_observation is None
        expected_calls = ([("GET","/props",None)] * 3
                          if reason == "control_unverified" else
                          [("GET","/props",None)])
        assert t.booking.calls==expected_calls
    assert t.booking.closed==1 and current_transport() is None


@pytest.mark.parametrize("raw,reason",[
    (b'{"private diagnostic detail":', "metadata_invalid_json"),
    (b'\xff', "metadata_invalid_json"),
    (b'x'*65, "metadata_response_too_large"),
    (b'{"n_ctx":16384,"n_ctx":262144}', "metadata_invalid_json"),
    (b'{"n_ctx":NaN}', "metadata_invalid_json"),
    (b'{"n_ctx":1e999}', "metadata_invalid_json"),
])
def test_booked_metadata_invalid_payload_remains_fail_closed(make_config,monkeypatch,raw,reason):
    from swaag.model import ModelQ4MetadataError
    import swaag.core_q4 as core

    class BadMetadata(FakeBooking):
        @contextmanager
        def response(self,path,body=None,*,method,timeout):
            self.calls.append((method,path,None))
            yield Reply(raw)

    monkeypatch.setattr(core,"MAX_METADATA_BYTES",64)
    with CoreQ4Transport(factory=BadMetadata) as t:
        with pytest.raises(ModelQ4MetadataError) as error:
            LlamaCppClient(profile(make_config)).context_limit_resolution()
        assert error.value.reason_code==reason
        assert "private diagnostic detail" not in str(error.value)
        assert t.booking.calls==[("GET","/props",None)]


@pytest.mark.parametrize("failure_mode", [
    None, "http_refusal", "template_rewrite", "count_conflict", "control_rpc",
    "usage_prompt_mismatch", "usage_prompt_missing", "usage_output_missing",
    "usage_output_overrun", "usage_total_conflict", "usage_output_bool",
])
def test_booked_controller_two_dependent_tools_and_typed_terminal(make_config, tmp_path, monkeypatch, failure_mode):
    """Actual controller, tools and journal; deterministic provider responses only."""
    from swaag.runtime import AgentRuntime
    from swaag.workers import WorkerManager
    from swaag.events import verify_event_integrity

    source = tmp_path / "source.py"
    source.write_text("def test_one():\n    pass\n\ndef test_two():\n    pass\n")
    expected = {"test_count": 2, "review_minutes": 13}
    output_schema = {"type": "object", "properties": {
        "test_count": {"type": "integer"}, "review_minutes": {"type": "integer"}},
        "required": ["test_count", "review_minutes"], "additionalProperties": False}

    class TwoToolBooking(FakeBooking):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.generations = []
            self.rendered_counts = {}

        @staticmethod
        def count(text):
            return len(re.findall(r"\w+|[^\w\s]", text))

        @staticmethod
        def render(messages):
            return "".join("<" + m["role"] + ">\n" + m["content"].strip()
                           + "\n</" + m["role"] + ">\n" for m in messages) + "<assistant>\n"

        @contextmanager
        def response(self, path, body=None, *, method, timeout):
            if path not in {"/tokenize", "/apply-template", "/v1/chat/completions"}:
                with super().response(path, body, method=method, timeout=timeout) as response:
                    yield response
                return
            data = json.loads(body)
            self.calls.append((method, path, data))
            if path == "/tokenize":
                content = data["content"]
                payload = {"tokens": [1] * self.count(content)}
                if (failure_mode == "count_conflict" and len(self.generations) == 1
                        and content in self.rendered_counts and "test_two" in content):
                    payload["n_tokens"] = 1
                raw = json.dumps(payload).encode()
            elif path == "/apply-template":
                prompt = self.render(data["messages"])
                if len(self.generations) == 1 and "test_two" in prompt:
                    if failure_mode == "http_refusal":
                        raise RuntimeError("service_http_403")
                    if failure_mode == "control_rpc":
                        raise RuntimeError("control_unverified") from subprocess.TimeoutExpired(
                            ["PRIVATE_CONTROL_COMMAND"], 35, output=b"PRIVATE_CONTROL_REPLY",
                            stderr=b"PRIVATE_CONTROL_STDERR")
                    if failure_mode == "template_rewrite":
                        prompt = prompt.replace("test_two", "other_test_name")
                self.rendered_counts[prompt] = self.count(prompt)
                raw = json.dumps({"prompt": prompt}).encode()
            else:
                index = len(self.generations)
                self.generations.append(data)
                prompt = self.render(data["messages"])
                assert prompt in self.rendered_counts
                schema_name = data["response_format"]["json_schema"]["name"]
                if index == 0:
                    assert schema_name == "agent_tool_call"
                    answer = {"tool_calls": [{"tool_name": "python_source_structure",
                               "arguments": {"path": str(source)}}]}
                elif index == 1:
                    assert schema_name == "agent_tool_call"
                    assert "top_level_test_functions" in prompt and "test_two" in prompt
                    answer = {"tool_calls": [{"tool_name": "calculator",
                               "arguments": {"expression": "2 * 3 + 7"}}]}
                elif index == 2:
                    assert schema_name == "agent_tool_call"
                    assert "2 * 3 + 7" in prompt
                    answer = {"tool_calls": []}
                else:
                    assert index == 3 and schema_name == "caller_terminal_result_v1"
                    assert "test_two" in prompt and "2 * 3 + 7" in prompt
                    answer = {"decision": {"complete": True, "result": expected}}
                payload = json.dumps(answer)
                usage = {"prompt_tokens": self.count(prompt),
                         "completion_tokens": self.count(payload)}
                if index == 1:
                    if failure_mode == "usage_prompt_mismatch":
                        usage["prompt_tokens"] += 1
                    elif failure_mode == "usage_prompt_missing":
                        del usage["prompt_tokens"]
                    elif failure_mode == "usage_output_missing":
                        del usage["completion_tokens"]
                    elif failure_mode == "usage_output_overrun":
                        usage["completion_tokens"] = data["max_tokens"] + 1
                    elif failure_mode == "usage_total_conflict":
                        usage["total_tokens"] = 1
                    elif failure_mode == "usage_output_bool":
                        usage["completion_tokens"] = True
                raw = b"".join(b"data: " + json.dumps(x).encode() + b"\n\n" for x in [
                    {"choices": [{"index": 0, "delta": {"content": payload}, "finish_reason": None}]},
                    {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                    {"choices": [], "usage": usage},
                ]) + b"data: [DONE]\n\n"
            self.active_responses += 1
            try:
                yield Reply(raw)
            finally:
                self.active_responses -= 1

    import swaag.model as model
    def forbidden(*args, **kwargs):
        raise AssertionError("Anonymous HTTP route attempted")
    monkeypatch.setattr(model.requests, "get", forbidden)
    monkeypatch.setattr(model.requests, "post", forbidden)
    cfg = profile(make_config)
    cfg.model.max_semantic_responsibilities_per_call = 1
    cfg.tools.enabled = ["python_source_structure", "calculator"]
    cfg.tools.allow_stateful_tools = True
    cfg.tools.allow_side_effect_tools = False
    cfg.runtime.max_turn_actions = 5
    cfg.runtime.max_validation_recovery_cycles = 1
    cfg.context.compact_on_overflow = False
    with CoreQ4Transport(factory=TwoToolBooking) as transport:
        runtime = AgentRuntime(cfg)
        manager = WorkerManager(runtime, max_workers=1)
        try:
            worker = manager.create(
                f"Inspect the Python file {source} with python_source_structure. "
                "Then calculate three minutes per top-level test plus seven minutes. "
                "Return the observed test count and calculated review minutes.",
                output_schema=output_schema, terminal_output=True)
            manager.start(worker.worker_id)
            record = manager.wait(worker.worker_id, timeout_seconds=30)
            rows = runtime.history.read_history(worker.session_id)
            if failure_mode and failure_mode.startswith("usage_"):
                assert record.status == "failed", "Contradictory provider usage must not authorize the calculator or terminal result"
                assert manager.structured_output(worker.worker_id) is None
                assert len(transport.booking.generations) == 2
                assert [e.payload["tool_name"] for e in rows if e.event_type == "tool_called"] == ["python_source_structure"]
                assert [e.payload["tool_name"] for e in rows if e.event_type == "tool_result"] == ["python_source_structure"]
                sent = [e for e in rows if e.event_type == "model_request_sent"]
                failures = [e for e in rows if e.event_type == "model_call_failed"]
                assert len(sent) == 2 and len(failures) == 1
                failure = failures[0].payload
                assert failure["call_id"] == sent[-1].payload["call_id"]
                assert failure["model_http_request_sent"] is True
                assert failure["provider_response_received"] is True
                assert failure["completion_result_verified"] is False
                assert failure["automatic_retry_suppressed"] is True
                expected_reason = {
                    "usage_prompt_mismatch": "usage_prompt_count_mismatch",
                    "usage_prompt_missing": "usage_prompt_count_invalid",
                    "usage_output_missing": "usage_completion_count_invalid",
                    "usage_output_overrun": "usage_completion_budget_exceeded",
                    "usage_total_conflict": "usage_total_count_conflict",
                    "usage_output_bool": "usage_completion_count_invalid",
                }[failure_mode]
                assert failure["reason_code"] == expected_reason
                rejected = failure["rejected_completion"]
                assert json.loads(rejected["text"]) == {"tool_calls": [
                    {"tool_name": "calculator", "arguments": {"expression": "2 * 3 + 7"}}]}
                assert len([e for e in rows if e.event_type == "model_response_received"]) == 1
                assert not any(e.event_type == "model_retry_scheduled" for e in rows)
                terminal = [e for e in rows if e.event_type == "turn_finished"]
                assert len(terminal) == 1 and terminal[0].payload["status"] == "failed"
                assert terminal[0].payload["termination_reason"] == "booked_usage_failure"
                assert terminal[0].payload["terminal_error"]["reason_code"] == expected_reason
                assert terminal[0].payload["tool_steps"] == 1
                assert terminal[0].payload["assistant_text"] == ""
                assert "caller_terminal_output" not in terminal[0].payload
                rebuilt = runtime.history.rebuild_from_history(worker.session_id,write_projections=False)
                assert rebuilt.metrics.failed_turns == 1 and rebuilt.metrics.successful_turns == 0
                assert runtime.history.read_active_run(worker.session_id) is None
                manager.shutdown(wait=True)
                fresh = WorkerManager(runtime,max_workers=1)
                try:
                    assert fresh.wait(worker.worker_id,timeout_seconds=1).status == "failed"
                    with pytest.raises(ValueError,match="uncertain|unverified|replay"):
                        fresh.resume(worker.worker_id)
                finally:
                    fresh.shutdown(wait=True)
                assert len(transport.booking.generations) == 2
                return
            if failure_mode:
                assert record.status == "failed", record.error
                reason, route, status = {
                    "http_refusal": ("service_http_refused", "/apply-template", 403),
                    "template_rewrite": ("metadata_message_content_changed", "/apply-template", None),
                    "count_conflict": ("metadata_token_count_conflict", "/tokenize", None),
                    "control_rpc": ("control_unverified", "/apply-template", None),
                }[failure_mode]
                assert manager.structured_output(worker.worker_id) is None
                assert len(transport.booking.generations) == 1
                results = [e for e in rows if e.event_type == "tool_result"]
                assert len(results) == 1 and results[0].payload["tool_name"] == "python_source_structure"
                assert results[0].payload["output"]["counts"]["top_level_test_functions"] == 2
                assert not any(e.event_type == "model_retry_scheduled" for e in rows)
                terminal = [e for e in rows if e.event_type == "turn_finished"]
                assert len(terminal) == 1, "Failed metadata preparation must have a durable terminal record"
                assert terminal[0].payload["status"] == "failed"
                failed = terminal[0].payload
                assert failed["assistant_text"] == "" and failed["tool_steps"] == 1
                assert failed["termination_reason"] == "booked_metadata_failure"
                observed = dict(failed["terminal_error"])
                if failure_mode == "control_rpc":
                    control = observed.pop("control_observation")
                    assert control["failure_kind"] == "subprocess_timeout"
                    assert control["transport_elapsed_seconds"] >= 0
                    assert "PRIVATE_CONTROL_" not in json.dumps(failed)
                    assert "PRIVATE_CONTROL_" not in record.error
                assert observed == {
                    "type":"ModelQ4MetadataError","method":"POST","path":route,
                    "reason_code":reason,"http_status":status}
                assert reason in record.error
                assert failed["budget_reports"] == [
                    e.payload["budget_report"] for e in rows if e.event_type=="model_request_sent"]
                assert "caller_terminal_output" not in failed
                rebuilt = runtime.history.rebuild_from_history(worker.session_id,write_projections=False)
                assert rebuilt.metrics.failed_turns == 1 and rebuilt.metrics.successful_turns == 0
                assert rebuilt.turn_count == 1
                assert runtime.history.read_active_run(worker.session_id) is None
                manager.shutdown(wait=True)
                fresh = WorkerManager(runtime,max_workers=1)
                try:
                    assert fresh.wait(worker.worker_id,timeout_seconds=1).status == "failed"
                    assert fresh.structured_output(worker.worker_id) is None
                finally:
                    fresh.shutdown(wait=True)
                assert len(transport.booking.generations) == 1
                return
            assert record.status == "completed", record.error
            assert manager.structured_output(worker.worker_id) == expected
            previous = None
            for event in rows:
                verify_event_integrity(event, previous)
                previous = event.hash
            calls = [e for e in rows if e.event_type == "tool_called"]
            results = [e for e in rows if e.event_type == "tool_result"]
            assert [e.payload["tool_name"] for e in calls] == ["python_source_structure", "calculator"]
            assert [e.payload["tool_name"] for e in results] == ["python_source_structure", "calculator"]
            assert results[0].payload["output"]["counts"]["top_level_test_functions"] == 2
            assert results[1].payload["output"]["result"] == 13
            assert calls[0].sequence < results[0].sequence < calls[1].sequence < results[1].sequence
            requests = [e for e in rows if e.event_type == "model_request_sent"]
            responses = [e for e in rows if e.event_type == "model_response_received"]
            assert len(requests) == len(responses) == len(transport.booking.generations) == 4
            for request, response, actual in zip(requests, responses, transport.booking.generations, strict=True):
                budget = request.payload["budget_report"]
                completion = response.payload["completion"]
                assert budget["exact"] and budget["fits"]
                assert budget["context_limit"] == 16384
                assert budget["input_tokens"] == completion["prompt_tokens"]
                assert request.payload["request"]["messages"] == actual["messages"]
                assert completion["raw_response"]["core_q4_booking"]["booking_id"] == transport.booking.id
            terminal = next(e for e in rows if e.event_type == "turn_finished")
            assert terminal.payload["caller_terminal_output"] == expected
        finally:
            manager.shutdown(wait=True)
        fresh = WorkerManager(runtime, max_workers=1)
        try:
            assert fresh.structured_output(worker.worker_id) == expected
        finally:
            fresh.shutdown(wait=True)
    assert transport.booking.closed == 1


def test_booked_preflight_failure_fences_exact_orchestrator_receipt(make_config):
    from swaag.communication import CommunicationService
    from swaag.model import ModelQ4MetadataError
    from swaag.runtime import AgentRuntime

    class RefusedBooking(FakeBooking):
        @contextmanager
        def response(self,path,body=None,*,method,timeout):
            if path=="/props":
                self.calls.append((method,path,None))
                raise RuntimeError("service_http_403")
            with super().response(path,body,method=method,timeout=timeout) as response:
                yield response

    cfg=profile(make_config)
    cfg.communication.fast_initial_reply=False
    cfg.communication.early_tool_acknowledgement=False
    with CoreQ4Transport(factory=RefusedBooking) as t:
        runtime=AgentRuntime(cfg)
        service=CommunicationService(runtime,orchestrator_runtime=runtime)
        try:
            receipt=service._receive_orchestrator_message("Inspect the permitted source.",
                                                          control_id="q4_metadata_refusal")
            with pytest.raises(ModelQ4MetadataError,match="HTTP 403"):
                service._process_orchestrator_receipt(receipt)
            state=runtime.history.rebuild_from_history(receipt["session_id"],write_projections=False)
            rows=runtime.history.read_history(state.session_id)
            terminal=[e for e in rows if e.event_type=="turn_finished"]
            assert len(terminal)==1 and terminal[0].payload["status"]=="failed"
            assert terminal[0].payload["terminal_control_ids"]==["q4_metadata_refusal"]
            assert state.metrics.failed_turns==1 and state.metrics.successful_turns==0
            assert not any(e.event_type=="model_request_sent" for e in rows)
            before=list(t.booking.calls)
            with pytest.raises(RuntimeError,match="automatic replay refused"):
                service._process_orchestrator_receipt(receipt)
            assert t.booking.calls==before
            assert len([e for e in runtime.history.read_history(state.session_id)
                        if e.event_type=="turn_finished"])==1
        finally:
            service.close()


@pytest.mark.parametrize("payload,reason", [
    ({"n_tokens": 1, "tokens": [1, 2, 3]}, "metadata_token_count_conflict"),
    ({"n_tokens": 3, "tokens": [1, -2, 3]}, "metadata_token_ids_invalid"),
    ({"tokens": [1, 2, 3], "token_ids": [1, 2]}, "metadata_token_count_conflict"),
    ({"tokens": [1, 2, 3], "token_ids": [1, 4, 3]}, "metadata_token_ids_conflict"),
    ({"n_tokens": True}, "metadata_token_count_invalid"),
    ({"tokens": []}, "metadata_token_count_invalid"),
])
def test_booked_tokenizer_rejects_contradictory_or_invalid_payload(make_config, payload, reason):
    from swaag.model import ModelQ4MetadataError

    class BadTokens(FakeBooking):
        @contextmanager
        def response(self, path, body=None, *, method, timeout):
            assert path == "/tokenize"
            self.calls.append((method, path, None))
            yield Reply(json.dumps(payload).encode())

    with CoreQ4Transport(factory=BadTokens) as t:
        c = LlamaCppClient(profile(make_config))
        with pytest.raises(ModelQ4MetadataError) as err:
            c.count_text("Nonempty exact source.")
        assert (err.value.method, err.value.path, err.value.reason_code) == (
            "POST", "/tokenize", reason)
        assert not hasattr(err.value, "network_request_sent")
        assert t.booking.calls == [("POST", "/tokenize", None)]


@pytest.mark.parametrize("payload,reason", [
    ({"model_alias": ALIAS, "default_generation_settings": {"n_ctx": True}}, "metadata_context_capacity_invalid"),
    ({"model_alias": ALIAS, "default_generation_settings": {"n_ctx": 0}}, "metadata_context_capacity_invalid"),
    ({"default_generation_settings": {"n_ctx": 16384}}, "metadata_model_alias_unverified"),
    ({"model_alias": "unverified other model", "default_generation_settings": {"n_ctx": 16384}}, "metadata_model_alias_unverified"),
])
def test_booked_invalid_context_metadata_is_durable_and_fences_receipt(make_config, payload, reason):
    from swaag.communication import CommunicationService
    from swaag.model import ModelQ4MetadataError
    from swaag.runtime import AgentRuntime

    class InvalidProps(FakeBooking):
        @contextmanager
        def response(self, path, body=None, *, method, timeout):
            if path != "/props":
                with super().response(path, body, method=method, timeout=timeout) as response:
                    yield response
                return
            self.calls.append((method, path, None))
            yield Reply(json.dumps(payload).encode())

    cfg = profile(make_config)
    cfg.communication.fast_initial_reply = False
    cfg.communication.early_tool_acknowledgement = False
    with CoreQ4Transport(factory=InvalidProps) as t:
        runtime = AgentRuntime(cfg)
        service = CommunicationService(runtime, orchestrator_runtime=runtime)
        try:
            receipt = service._receive_orchestrator_message("Inspect the permitted source.",
                control_id="q4_invalid_context_metadata")
            with pytest.raises(ModelQ4MetadataError) as err:
                service._process_orchestrator_receipt(receipt)
            assert (err.value.method, err.value.path, err.value.reason_code) == (
                "GET", "/props", reason)
            state = runtime.history.rebuild_from_history(receipt["session_id"], write_projections=False)
            rows = runtime.history.read_history(state.session_id)
            terminal = [e for e in rows if e.event_type == "turn_finished"]
            assert len(terminal) == 1
            assert terminal[0].payload["status"] == "failed"
            assert terminal[0].payload["terminal_control_ids"] == ["q4_invalid_context_metadata"]
            assert terminal[0].payload["terminal_error"]["reason_code"] == reason
            assert state.metrics.failed_turns == 1 and state.metrics.successful_turns == 0
            assert not any(e.event_type == "model_request_sent" for e in rows)
            before = list(t.booking.calls)
            with pytest.raises(RuntimeError, match="automatic replay refused"):
                service._process_orchestrator_receipt(receipt)
            assert t.booking.calls == before
        finally:
            service.close()


@pytest.mark.parametrize("fast_stage", [False, True])
def test_booked_usage_rejection_fences_exact_orchestrator_receipt(make_config, fast_stage, tmp_path):
    """Neither fast fallback nor reconnect may regenerate a rejected response."""
    from swaag.communication import CommunicationService
    from swaag.model import ModelQ4UsageError
    from swaag.runtime import AgentRuntime

    class ContradictoryUsage(FakeBooking):
        @contextmanager
        def response(self, path, body=None, *, method, timeout):
            if path != "/v1/chat/completions":
                with super().response(path,body,method=method,timeout=timeout) as response:
                    yield response
                return
            data = json.loads(body)
            self.calls.append((method,path,data))
            content = json.dumps({"mode":"answer","reply":"Unverified reply"})
            chunks = [
                {"choices":[{"index":0,"delta":{"content":content},"finish_reason":None}]},
                {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]},
                {"choices":[],"usage":{"prompt_tokens":4,"completion_tokens":9}},
            ]
            raw = b"".join(b"data: " + json.dumps(x).encode() + b"\n\n" for x in chunks)
            yield Reply(raw+b"data: [DONE]\n\n")

    cfg=profile(make_config)
    cfg.communication.fast_initial_reply=fast_stage
    cfg.communication.early_tool_acknowledgement=False
    cfg.runtime.completion_evaluation_enabled=False
    with CoreQ4Transport(factory=ContradictoryUsage) as t:
        runtime=AgentRuntime(cfg)
        service=CommunicationService(runtime,orchestrator_runtime=runtime)
        try:
            receipt=service._receive_orchestrator_message("Who are you?",control_id="usage_refusal")
            with pytest.raises(ModelQ4UsageError,match="usage_prompt_count_mismatch"):
                service._process_orchestrator_receipt(receipt)
            rows=runtime.history.read_history(receipt["session_id"])
            failure=[e for e in rows if e.event_type=="model_call_failed"]
            assert len(failure)==1
            assert failure[0].payload["terminal_control_ids"]==["usage_refusal"]
            assert failure[0].payload["provider_response_received"] is True
            assert not any(e.event_type in ("model_response_received","tool_called","assistant_progress") for e in rows)
            sent=[call for call in t.booking.calls if call[1]=="/v1/chat/completions"]
            assert len(sent)==1
            assert sent[0][2]["response_format"]["json_schema"]["name"] == (
                "fast_foreground_response" if fast_stage else "agent_action")
            terminal=[e for e in rows if e.event_type=="turn_finished"]
            if fast_stage:
                assert not terminal
                fast_error=next(e for e in rows if e.event_type=="orchestrator_interaction_unavailable")
                assert fast_error.payload["control_id"]=="usage_refusal" and fast_error.payload["booked_failure_no_replay"]
            else:
                assert len(terminal)==1 and terminal[0].payload["termination_reason"]=="booked_usage_failure"
            before=list(t.booking.calls)
            with pytest.raises(RuntimeError,match="automatic replay refused"):
                service._process_orchestrator_receipt(receipt)
            assert t.booking.calls==before
            # A crash can leave only the durable model failure, before the
            # terminal-turn or fast-stage exception handler has run.
            # Reopen the exact original canonical prefix in an independent
            # private fixture store, with the original event identities and
            # hashes preserved. Do not stub the authority lookup itself.
            from swaag.history import HistoryStore
            from dataclasses import asdict
            from swaag.utils import stable_json_dumps
            interrupted = HistoryStore(tmp_path / "before-terminal-history")
            sid = receipt["session_id"]
            prefix = [event for event in rows if event.sequence <= failure[0].sequence]
            assert prefix[-1] == failure[0]
            assert not any(event.event_type in ("turn_finished", "orchestrator_interaction_unavailable")
                           for event in prefix)
            path = interrupted.history_path(sid)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(stable_json_dumps(asdict(event)) + "\n"
                                    for event in prefix), encoding="utf-8")
            original_prefix = path.read_bytes()
            assert interrupted.read_history(sid) == prefix
            with pytest.raises(RuntimeError,match="automatic replay refused"):
                service._reject_recorded_model_failure(interrupted, sid, "usage_refusal")
            service._reject_recorded_model_failure(interrupted, sid, "another_receipt")
            assert path.read_bytes() == original_prefix
            assert t.booking.calls == before
        finally:
            service.close()


def test_packaged_core_q4_aligns_default_transport_and_hard_wall():
    from importlib.resources import files, as_file
    with as_file(files("swaag").joinpath("assets/core-q4.toml")) as path:
        cfg = load_config([path], env={})
    assert cfg.model.timeout_seconds == cfg.model.max_generation_wall_seconds == 600
    assert cfg.context.initial_action_desired_output_tokens == 2048
    assert cfg.context.max_action_output_tokens == 2048
    assert cfg.model.max_retries == 0 and not cfg.model.cache_enabled
    assert cfg.model.llama_cpp_idle_slot_wait_seconds == 0
    contract = ContractSpec(name="bounded", mode="json_schema", json_schema={
        "type":"object","properties":{"answer":{"type":"integer"}},
        "required":["answer"],"additionalProperties":False,
    })
    with CoreQ4Transport(factory=FakeBooking) as transport:
        client = LlamaCppClient(cfg)
        for kind, prompt, max_tokens, live in (
            ("action_terminal_response","small",32,False),
            ("verification","small",32,False),
            ("action_tool_call","x"*1201,256,True),
        ):
            policy=client.select_request_policy(contract=contract,kind=kind,
                prompt=prompt,max_tokens=max_tokens,live_mode=live)
            assert policy.effective_timeout_seconds == 600
            stream=transport.stream(cfg,BASE+"/v1/chat/completions",
                {"model":ALIAS},timeout=policy.effective_timeout_seconds)
            assert stream.timeout == 600
        # The existing absolute transport ceiling remains in force.
        assert transport.stream(cfg,BASE+"/v1/chat/completions",
            {"model":ALIAS},timeout=900).timeout==600
        assert transport.booking.calls==[]


def test_core_q4_explicit_shorter_policy_remains_effective(tmp_path):
    from importlib.resources import files, as_file
    override=tmp_path/"short.toml"
    override.write_text("[model]\ntimeout_seconds=60\nstructured_timeout_seconds=80\n"
                        "verification_timeout_seconds=90\nbenchmark_timeout_seconds=100\n"
                        "max_generation_wall_seconds=150\n")
    with as_file(files("swaag").joinpath("assets/core-q4.toml")) as path:
        cfg=load_config([path,override],env={})
    assert cfg.model.max_generation_wall_seconds==150
    contract=ContractSpec(name="bounded",mode="json_schema",json_schema={
        "type":"object","properties":{"answer":{"type":"integer"}},
        "required":["answer"],"additionalProperties":False,
    })
    with CoreQ4Transport(factory=FakeBooking) as transport:
        c=LlamaCppClient(cfg)
        for kind,prompt,maximum,live,expected in (
            ("action_terminal_response","small",32,False,80),
            ("verification","small",32,False,90),
            ("action_tool_call","x"*1201,256,True,100),
        ):
            policy=c.select_request_policy(contract=contract,kind=kind,prompt=prompt,
                 max_tokens=maximum,live_mode=live)
            assert policy.effective_timeout_seconds==expected
            assert transport.stream(cfg,BASE+"/v1/chat/completions",
                {"model":ALIAS},timeout=expected).timeout==expected
        assert transport.booking.calls==[]


def test_transport_can_bind_authorized_consumer_project():
    seen={}
    class Booking(FakeBooking):
        def __init__(self, project, name, **kwargs):
            seen['project']=project
            super().__init__(PROJECT,name,**kwargs)
            self.project=project
    with CoreQ4Transport(factory=Booking, project='owner-20261103-swaag-voice-agent-newchat') as t:
        assert t.booking.project == 'owner-20261103-swaag-voice-agent-newchat'
        assert t.evidence()['project'] == 'owner-20261103-swaag-voice-agent-newchat'
        assert t.cli_booking_observation()['project'] == 'owner-20261103-swaag-voice-agent-newchat'
    assert seen['project'] == 'owner-20261103-swaag-voice-agent-newchat'

def test_transport_rejects_invalid_consumer_project():
    with pytest.raises(ValueError, match='project identity'):
        CoreQ4Transport(project='not-owner-project')


def test_core_q4_cli_extracts_parent_owned_bundle_without_forwarding_identity_flags():
    from swaag.core_q4 import ManagedBundleBinding, _extract_managed_bundle_args

    binding, remaining = _extract_managed_bundle_args([
        "--managed-bundle-booking-id", "bk_" + "a" * 32,
        "--managed-bundle-request-key", "swaag-q4-managed-acceptance",
        "--managed-bundle-generation", "7",
        "ask", "--root", "/tmp/swaag-workspace", "Read and summarize the files.",
    ])
    assert binding == ManagedBundleBinding(
        "bk_" + "a" * 32, "swaag-q4-managed-acceptance", 7
    )
    assert remaining == [
        "ask", "--root", "/tmp/swaag-workspace", "Read and summarize the files."
    ]


@pytest.mark.parametrize("args", [
    ["--managed-bundle-booking-id", "bk_" + "a" * 32],
    ["--managed-bundle-request-key", "swaag-q4-managed-acceptance"],
    ["--managed-bundle-generation", "7"],
    ["--managed-bundle-booking-id", "bk_" + "a" * 32,
     "--managed-bundle-request-key", "swaag-q4-managed-acceptance"],
])
def test_core_q4_cli_rejects_partial_parent_owned_bundle_identity(args):
    from swaag.core_q4 import _extract_managed_bundle_args
    with pytest.raises(SystemExit, match="requires booking id, request key, and generation"):
        _extract_managed_bundle_args(args)


def test_core_q4_cli_accepts_verified_parent_lease_retention_as_completion():
    from swaag.core_q4 import _cli_completion_is_verified

    assert _cli_completion_is_verified({"lease_terminal_observed": True})
    parent = {
        "lease_terminal_observed": False,
        "booking_lifecycle": "parent_owned_managed_bundle",
        "local_detached": True,
        "state": "active",
        "release_state": None,
        "booking_id": "bk_" + "b" * 32,
        "generation": 3,
    }
    assert _cli_completion_is_verified(parent)
    for key, value in (("local_detached", False), ("state", "draining"),
                       ("release_state", "unverified"), ("generation", 0),
                       ("booking_id", None)):
        invalid = dict(parent)
        invalid[key] = value
        assert not _cli_completion_is_verified(invalid)


def test_standalone_apply_template_control_failure_is_not_replayed(make_config):
    from swaag.model import ModelQ4MetadataError

    class ApplyTemplateFailure(FakeBooking):
        @contextmanager
        def response(self, path, body=None, *, method, timeout):
            self.calls.append((method, path, json.loads(body) if body is not None else None))
            raise RuntimeError("control_unverified")
            yield  # pragma: no cover

    cfg = profile(make_config)
    with CoreQ4Transport(factory=ApplyTemplateFailure) as transport:
        with pytest.raises(ModelQ4MetadataError) as caught:
            transport.request(cfg, "POST", BASE + "/apply-template",
                              json={"messages": [{"role": "user", "content": "fixture"}]})
        assert caught.value.reason_code == "control_unverified"
        assert caught.value.method == "POST"
        assert caught.value.path == "/apply-template"
        assert len(transport.booking.calls) == 1


def test_standalone_apply_template_control_failure_is_not_replayed(make_config):
    from swaag.model import ModelQ4MetadataError

    class ApplyTemplateFailure(FakeBooking):
        @contextmanager
        def response(self, path, body=None, *, method, timeout):
            self.calls.append((method, path, json.loads(body) if body is not None else None))
            raise RuntimeError("control_unverified")
            yield  # pragma: no cover

    cfg = profile(make_config)
    with CoreQ4Transport(factory=ApplyTemplateFailure) as transport:
        with pytest.raises(ModelQ4MetadataError) as caught:
            transport.request(cfg, "POST", BASE + "/apply-template",
                              json={"messages": [{"role": "user", "content": "fixture"}]})
        assert caught.value.reason_code == "control_unverified"
        assert caught.value.method == "POST"
        assert caught.value.path == "/apply-template"
        assert len(transport.booking.calls) == 1
