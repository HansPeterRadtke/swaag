"""Measure existing booked metadata calls, without adding authority or I/O."""
from contextlib import contextmanager
from types import SimpleNamespace
import json
import threading

import pytest

import swaag.core_q4 as core
from swaag.core_q4 import CoreQ4Transport, BASE
from swaag.model import ModelBackendSlotAdmissionError, ModelQ4MetadataError
from swaag.runtime import AgentRuntime, PreparedCall
from tests.test_booked_prompt_admission import MetadataOnly, StableBooking, MESSAGES, CONTRACT, assembly
from tests.test_core_q4 import profile


class Clock:
    def __init__(self):
        self.ns = 0
    def monotonic_ns(self):
        return self.ns
    def monotonic(self):
        return self.ns / 1e9
    def advance(self, ns):
        self.ns += ns


class ObservedBooking(MetadataOnly):
    """Invoke the real transport factory; never connect the returned object."""
    clock = None
    def __init__(self, *args, connection_factory, **kwargs):
        super().__init__(*args, **kwargs)
        self.factory = connection_factory
        self.mode = "complete"
    @contextmanager
    def response(self, path, body=None, *, method, timeout):
        self.clock.advance(11)
        if self.mode == "before":
            self.calls.append((method, path))
            raise RuntimeError("control_unverified")
        if self.mode != "missing":
            self.factory("10.8.0.7", 14829, timeout)
            if self.mode == "double":
                self.factory("10.8.0.7", 14829, timeout)
        self.clock.advance(23)
        if self.mode == "after":
            self.calls.append((method, path))
            raise RuntimeError("service_response_unverified")
        with super().response(path, body, method=method, timeout=timeout) as reply:
            yield reply
        self.clock.advance(37)


def rows(snapshot):
    assert snapshot["schema"] == "booked_metadata_timing_v1"
    return {(r["method"], r["path"]): r for r in snapshot["routes"]}


def assert_partition(row):
    assert (row["before_connection_factory_ns"]
            + row["connection_factory_to_response_ns"]
            + row["response_to_exit_ns"] == row["complete_phase_elapsed_ns"])
    assert row["complete_phase_observations"] <= row["attempts"]
    assert row["complete_phase_elapsed_ns"] <= row["helper_elapsed_ns"]


def test_exact_complete_phase_aggregates_and_nested_scopes(make_config, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(core, "time", clock)
    monkeypatch.setattr(ObservedBooking, "clock", clock)
    monkeypatch.setattr(core.http.client, "HTTPConnection", lambda *a, **k: object())
    cfg = profile(make_config)
    with CoreQ4Transport(factory=ObservedBooking) as t:
        with t.metadata_timing_scope() as outer:
            with pytest.raises(RuntimeError, match="still active"):
                outer.snapshot()
            t.request(cfg, "GET", BASE+"/props")
            with t.metadata_timing_scope() as inner:
                t.request(cfg, "GET", BASE+"/props")
                t.request(cfg, "POST", BASE+"/tokenize", json={"content":"PRIVATE_FIXTURE"})
            inner_result = inner.snapshot()
        result = outer.snapshot()
        p = rows(result)["GET", "/props"]
        assert p["attempts"] == p["transport_completed"] == p["complete_phase_observations"] == 2
        assert p["factory_observed"] == p["response_observed"] == 2
        assert p["helper_elapsed_ns"] == p["complete_phase_elapsed_ns"] == 142
        assert p["before_connection_factory_ns"] == 22
        assert p["connection_factory_to_response_ns"] == 46
        assert p["response_to_exit_ns"] == 74
        assert p["lock_wait_ns"] == 0
        assert result["scope_elapsed_ns"] == 213
        assert inner_result["scope_elapsed_ns"] == 142
        assert rows(inner_result)["GET","/props"]["attempts"] == 1
        assert rows(result)["POST","/tokenize"]["attempts"] == 1
        assert all(assert_partition(r) is None for r in result["routes"])
        assert "PRIVATE_FIXTURE" not in json.dumps(result)
        # No added calls, and no observation escapes the closed scope.
        assert t.booking.calls == [("GET","/props"),("GET","/props"),("POST","/tokenize")]
        t.request(cfg, "GET", BASE+"/props")
        assert outer.snapshot() == result
        assert getattr(t._metadata_timing_local, "scopes", ()) == ()


@pytest.mark.parametrize("mode,completed,factory,response,elapsed", [
    ("before",0,0,0,33), ("after",0,1,0,34),
    ("missing",1,0,1,71), ("double",1,1,1,71),
])
def test_partial_or_ambiguous_milestones_do_not_claim_phase_partition(
        make_config, monkeypatch, mode, completed, factory, response, elapsed):
    clock=Clock()
    monkeypatch.setattr(core,"time",clock)
    monkeypatch.setattr(ObservedBooking,"clock",clock)
    monkeypatch.setattr(core.http.client,"HTTPConnection",lambda *a,**k:object())
    cfg=profile(make_config)
    with CoreQ4Transport(factory=ObservedBooking) as t:
        t.booking.mode=mode
        with t.metadata_timing_scope() as scope:
            if completed:
                t.request(cfg,"GET",BASE+"/props")
            else:
                with pytest.raises(ModelQ4MetadataError):
                    t.request(cfg,"GET",BASE+"/props")
            with pytest.raises(ModelBackendSlotAdmissionError):
                t.request(cfg,"GET",BASE+"/slots")
        r=rows(scope.snapshot())["GET","/props"]
        expected_attempts = 3 if mode == "before" else 1
        assert r["attempts"]==expected_attempts and r["transport_completed"]==completed
        assert r["factory_observed"]==factory and r["response_observed"]==response
        assert r["helper_elapsed_ns"]==elapsed and r["complete_phase_observations"]==0
        assert r["complete_phase_elapsed_ns"]==0
        assert_partition(r)
        assert getattr(t._metadata_timing_local,"attempt",None) is None
        expected_calls = [("GET","/props")] * expected_attempts
        assert t.booking.calls==expected_calls


def test_scope_is_thread_local_and_does_not_observe_generation(make_config):
    cfg=profile(make_config)
    with CoreQ4Transport(factory=StableBooking) as t:
        result=[]
        errors=[]
        def other():
            try:
                with t.metadata_timing_scope() as own:
                    t.request(cfg,"GET",BASE+"/props")
                result.append(own.snapshot())
            except BaseException as exc:
                errors.append(exc)
        with t.metadata_timing_scope() as main:
            thread=threading.Thread(target=other)
            thread.start();thread.join(10)
            assert not thread.is_alive() and not errors
            t.request(cfg,"GET",BASE+"/v1/models")
            from swaag.model import LlamaCppClient
            c=LlamaCppClient(cfg)
            generated=c.send_completion({"model":core.ALIAS,"messages":[{"role":"user","content":"fixture"}],"max_tokens":32})
            assert generated.text=="{}"
        assert set(rows(main.snapshot()))=={("GET","/v1/models")}
        assert set(rows(result[0]))=={("GET","/props")}
        assert t.booking.calls==[("GET","/props"),("GET","/v1/models"),("POST","/v1/chat/completions")]


def test_runtime_records_separate_compilation_and_dispatch_timings(make_config):
    with CoreQ4Transport(factory=StableBooking) as t:
        cfg=profile(make_config)
        rt=AgentRuntime(cfg)
        state=rt.history.create(config_fingerprint=cfg.config_fingerprint(),
                    model_base_url=cfg.model.base_url,session_id="timing_fixture")
        a=assembly()
        comp=rt._compile_context(state,a,CONTRACT,minimum_output_tokens=32,
                    desired_output_tokens=32,include_prompt_instructions=False)
        timing=comp.accounting()["booked_metadata_timing"]
        r=rows(timing)
        assert {k:v["attempts"] for k,v in r.items()}=={
            ("GET","/v1/models"):1,("GET","/props"):2,
            ("POST","/apply-template"):1,("POST","/tokenize"):1}
        assert sum(x["attempts"] for x in r.values())==len(t.booking.calls)
        assert all(x["transport_completed"]==x["attempts"] and
                   x["complete_phase_observations"]==0 for x in r.values())
        assert comp.report.exact and comp.report.fits and comp.report.input_tokens==3
        rt.history.record_event(state,"context_compiled",{"kind":"action","prompt_mode":"standard",
                                        "accounting":comp.accounting()})
        rt._record_prompt_built(state,a,CONTRACT,comp.report)
        completed=rt._execute_model_call(state,PreparedCall(a,comp.report,"standard",CONTRACT))
        assert completed.text=="{}" and completed.prompt_tokens==3
        history=rt.history.read_history(state.session_id)
        contexts=[e for e in history if e.type=="context_compiled"]
        requests=[e for e in history if e.type=="model_request_sent"]
        assert len(contexts)==len(requests)==1
        assert contexts[0].payload["accounting"]["booked_metadata_timing"]==timing
        dispatch=rows(requests[0].payload["booked_dispatch_metadata_timing"])
        assert {k:v["attempts"] for k,v in dispatch.items()}=={
            ("GET","/v1/models"):1,("GET","/props"):1}
        assert requests[0].payload["context_provenance"]["context_compiled"]["event_hash"]==contexts[0].hash
        assert t.booking.calls[-1]==("POST","/v1/chat/completions")
        assert sum(path=="/v1/chat/completions" for _,path in t.booking.calls)==1
        assert "PRIVATE_FIXTURE" not in json.dumps([timing,dispatch_as_json(dispatch)])
        assert all(x["scope_elapsed_ns"]>=0 for x in (timing,requests[0].payload["booked_dispatch_metadata_timing"]))


def dispatch_as_json(dispatch):
    return list(dispatch.values())


def test_failed_dispatch_still_has_no_sent_event(make_config):
    with CoreQ4Transport(factory=StableBooking) as t:
        cfg=profile(make_config)
        rt=AgentRuntime(cfg)
        state=rt.history.create(config_fingerprint=cfg.config_fingerprint(),
                    model_base_url=cfg.model.base_url,session_id="timing_refusal_fixture")
        a=assembly()
        comp=rt._compile_context(state,a,CONTRACT,minimum_output_tokens=32,
                    desired_output_tokens=32,include_prompt_instructions=False)
        rt.history.record_event(state,"context_compiled",{"kind":"action","prompt_mode":"standard",
                                        "accounting":comp.accounting()})
        rt._record_prompt_built(state,a,CONTRACT,comp.report)
        t.booking.capacity=8192
        with pytest.raises(ModelQ4MetadataError,match="metadata_prompt_protocol_changed"):
            rt._execute_model_call(state,PreparedCall(a,comp.report,"standard",CONTRACT))
        assert not any(e.type=="model_request_sent" for e in rt.history.read_history(state.session_id))
        assert not any(path=="/v1/chat/completions" for _,path in t.booking.calls)
        assert getattr(t._metadata_timing_local,"scopes",())==()
