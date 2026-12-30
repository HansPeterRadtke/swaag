"""Model-free enrolled prompt admission regressions (no actual helper or HTTP).

Keep these cases alongside test_core_q4. A fake resident supplies metadata
and fixed responses; the real model client and inference queue are exercised.
"""
import contextlib
import hashlib
import io
import json
from dataclasses import replace

import pytest

from swaag.core_q4 import ALIAS, PROJECT, RESOURCE, CoreQ4Transport
from swaag.model import LlamaCppClient, ModelQ4MetadataError
from swaag.runtime import AgentRuntime, PreparedCall
from swaag.types import BudgetReport, ContractSpec, PromptAssembly, PromptComponent, PromptMessageRange
from tests.test_core_q4 import profile


class Reply(io.BytesIO):
    status=200
class MetadataOnly:
    def __init__(self,project,resident,**kw):
        assert project==PROJECT and resident=="q4"
        self.project=project;self.resource=RESOURCE;self.id="bk_"+"1"*32
        self.row={"state":"active","claims":{RESOURCE:"shared"},"generation":1}
        self.release_state=None;self.calls=[];self.capacity=16384
        self.template="fixture-template";self.count=3;self.catalog_identity="same"
        self.props_schedule=[];self.models_schedule=[]
    def __enter__(self):return self
    def __exit__(self,*exc):
        self.release_state="released";self.row["state"]="released"
    @contextlib.contextmanager
    def response(self,path,body=None,*,method,timeout):
        self.calls.append((method,path))
        if path=="/props":
            cap,template=self.props_schedule.pop(0) if self.props_schedule else (self.capacity,self.template)
            data={"model_alias":ALIAS,"chat_template":template,"default_generation_settings":{"n_ctx":cap},
                  "model_path":"fixture.gguf","build_info":"fixture-build","bos_token":"fixture-bos"}
        elif path=="/v1/models":
            ident=self.models_schedule.pop(0) if self.models_schedule else self.catalog_identity
            data={"data":[{"id":ALIAS,"root":ident,"context_length":262144}]}
        elif path=="/apply-template":
            messages=json.loads(body)["messages"]
            data={"prompt":"\n".join(x["content"] for x in messages)}
        elif path=="/tokenize":
            data={"tokens":list(range(self.count))}
        else:raise AssertionError("No generation or external request is permitted")
        yield Reply(json.dumps(data).encode())

MESSAGES = [{"role": "system", "content": "System rule. "},
            {"role": "user", "content": "Fixed permitted source task."}]
CONTRACT = ContractSpec("fixture", "json_schema", {
    "type": "object", "properties": {}, "required": [], "additionalProperties": False})


def assembly():
    parts = [PromptComponent(name="system", text=MESSAGES[0]["content"]),
             PromptComponent(name="user", text=MESSAGES[1]["content"])]
    return PromptAssembly(kind="action", prompt_mode="standard",
        prompt_text="".join(p.text for p in parts), components=parts,
        message_ranges=[PromptMessageRange(role="system", component_start=0, component_end=1),
                        PromptMessageRange(role="user", component_start=1, component_end=2)])


def test_native_template_and_capacity_are_bound_to_protocol(make_config):
    with CoreQ4Transport(factory=MetadataOnly) as t:
        c = LlamaCppClient(profile(make_config))
        result = c.render_chat_prompt(MESSAGES)
        identity = result["prompt_protocol_sha256"]
        c.verify_prompt_protocol(identity)
        t.booking.capacity = 8192
        with pytest.raises(ModelQ4MetadataError):
            c.verify_prompt_protocol(identity)
        t.booking.capacity = 16384
        t.booking.template = "changed-template"
        with pytest.raises(ModelQ4MetadataError):
            c.verify_prompt_protocol(identity)
        assert not any(path == "/v1/chat/completions" for _, path in t.booking.calls)


def test_booked_render_brackets_tokenization_once_and_dispatch_reads_fresh(make_config):
    with CoreQ4Transport(factory=MetadataOnly) as t:
        c = LlamaCppClient(profile(make_config))
        rendering = c.render_chat_prompt(MESSAGES)
        assert t.booking.calls == [
            ("GET", "/v1/models"), ("GET", "/props"),
            ("POST", "/apply-template"), ("POST", "/tokenize"),
        ]
        p, h = rendering["prompt"], rendering["prompt_protocol_sha256"]
        assert rendering["input_token_count"] == "3"
        report = BudgetReport(context_limit=16384,input_tokens=3,reserved_response_tokens=32,
                   safety_margin_tokens=16,required_tokens=51,non_context_tokens=0,
                   fits=True,exact=True,breakdown=[])
        request = c.build_completion_request(p,max_tokens=32,contract=CONTRACT,messages=MESSAGES)
        c.verify_booked_prompt_accounting(p,h,report)
        assert len(t.booking.calls)==4
        c.verify_booked_dispatch(p,h,report,request)
        assert t.booking.calls[4:]==[("GET","/v1/models"),("GET","/props")]
        # A subsequent rendering reuses the last dispatch-verified metadata
        # snapshot and performs only native apply-template/tokenize work.
        t.booking.count=7
        fresh=c.render_chat_prompt(MESSAGES)
        assert fresh["input_token_count"]=="7"
        assert t.booking.calls[6:]==[("POST","/apply-template"),("POST","/tokenize")]
        with pytest.raises(ModelQ4MetadataError,match="metadata_token_budget_changed"):
            c.verify_booked_dispatch(p,h,report,request)


def test_transient_metadata_control_failure_is_retried(make_config):
    class FlakyMetadata(MetadataOnly):
        failed=False
        @contextlib.contextmanager
        def response(self,path,body=None,*,method,timeout):
            if path == "/apply-template" and not self.failed:
                self.failed=True
                self.calls.append((method,path))
                raise RuntimeError("control_unverified")
            with super().response(path,body,method=method,timeout=timeout) as response:
                yield response
    with CoreQ4Transport(factory=FlakyMetadata) as t:
        c=LlamaCppClient(profile(make_config))
        rendering=c.render_chat_prompt(MESSAGES)
        assert rendering["input_token_count"] == "3"
        assert t.booking.calls == [
            ("GET", "/v1/models"), ("GET", "/props"),
            ("POST", "/apply-template"), ("POST", "/apply-template"),
            ("POST", "/tokenize"),
        ]

def test_transient_metadata_control_failure_can_recover_after_multiple_retries(make_config):
    class MultiFlaky(MetadataOnly):
        failures=4
        @contextlib.contextmanager
        def response(self,path,body=None,*,method,timeout):
            if path == "/tokenize" and self.failures:
                self.failures -= 1
                self.calls.append((method,path))
                raise RuntimeError("control_unverified")
            with super().response(path,body,method=method,timeout=timeout) as response:
                yield response
    with CoreQ4Transport(factory=MultiFlaky) as t:
        c=LlamaCppClient(profile(make_config))
        rendering=c.render_chat_prompt(MESSAGES)
        assert rendering["input_token_count"] == "3"
        assert t.booking.calls[-1] == ("POST","/tokenize")
        assert t.booking.calls.count(("POST","/tokenize")) == 5


def test_persistent_metadata_control_failure_stays_terminal(make_config):
    class AlwaysFlaky(MetadataOnly):
        @contextlib.contextmanager
        def response(self,path,body=None,*,method,timeout):
            if path == "/apply-template":
                self.calls.append((method,path))
                raise RuntimeError("control_unverified")
            with super().response(path,body,method=method,timeout=timeout) as response:
                yield response
    with CoreQ4Transport(factory=AlwaysFlaky) as t:
        c=LlamaCppClient(profile(make_config))
        with pytest.raises(ModelQ4MetadataError,match="control_unverified"):
            c.render_chat_prompt(MESSAGES)
        assert t.booking.calls == [
            ("GET", "/v1/models"), ("GET", "/props"),
            ("POST", "/apply-template"), ("POST", "/apply-template"),
            ("POST", "/apply-template"), ("POST", "/apply-template"),
            ("POST", "/apply-template"),
        ]


def test_render_does_not_repeat_booked_metadata_between_turns(make_config):
    with CoreQ4Transport(factory=MetadataOnly) as t:
        c=LlamaCppClient(profile(make_config))
        first=c.render_chat_prompt(MESSAGES)
        report=BudgetReport(context_limit=16384,input_tokens=3,reserved_response_tokens=32,
                           safety_margin_tokens=16,required_tokens=51,non_context_tokens=0,
                           fits=True,exact=True,breakdown=[])
        request=c.build_completion_request(first["prompt"],max_tokens=32,contract=CONTRACT,messages=MESSAGES)
        c.verify_booked_dispatch(first["prompt"],first["prompt_protocol_sha256"],report,request)
        before=len(t.booking.calls)
        second=c.render_chat_prompt(MESSAGES)
        assert second["prompt_protocol_sha256"]==first["prompt_protocol_sha256"]
        assert t.booking.calls[before:]==[("POST","/apply-template"),("POST","/tokenize")]

def test_failed_fresh_dispatch_clears_cached_booked_metadata(make_config):
    class FaultAtRequest(MetadataOnly):
        @contextlib.contextmanager
        def response(self,path,body=None,*,method,timeout):
            if len(self.calls) >= 4 and path in {"/v1/models", "/props"}:
                self.calls.append((method,path))
                raise RuntimeError("control_unverified")
            with super().response(path,body,method=method,timeout=timeout) as response:
                yield response
    with CoreQ4Transport(factory=FaultAtRequest) as t:
        c=LlamaCppClient(profile(make_config))
        rendering=c.render_chat_prompt(MESSAGES)
        report=BudgetReport(context_limit=16384,input_tokens=3,reserved_response_tokens=32,
                           safety_margin_tokens=16,required_tokens=51,non_context_tokens=0,
                           fits=True,exact=True,breakdown=[])
        request=c.build_completion_request(rendering["prompt"],max_tokens=32,contract=CONTRACT,messages=MESSAGES)
        with pytest.raises(ModelQ4MetadataError,match="control_unverified"):
            c.verify_booked_dispatch(rendering["prompt"],rendering["prompt_protocol_sha256"],report,request)
        assert c._booked_protocol_snapshot is None

def test_booked_dispatch_reuses_verified_protocol_snapshot(make_config):
    with CoreQ4Transport(factory=MetadataOnly) as t:
        c=LlamaCppClient(profile(make_config))
        first=c.render_chat_prompt(MESSAGES)
        report=BudgetReport(context_limit=16384,input_tokens=3,reserved_response_tokens=32,
                           safety_margin_tokens=16,required_tokens=51,non_context_tokens=0,
                           fits=True,exact=True,breakdown=[])
        request=c.build_completion_request(first["prompt"],max_tokens=32,contract=CONTRACT,messages=MESSAGES)
        c.verify_booked_dispatch(first["prompt"],first["prompt_protocol_sha256"],report,request)
        before=len(t.booking.calls)
        c.verify_booked_dispatch(first["prompt"],first["prompt_protocol_sha256"],report,request)
        assert t.booking.calls[before:]==[]


def test_booked_protocol_snapshot_is_shared_across_client_instances(make_config):
    with CoreQ4Transport(factory=MetadataOnly) as t:
        c1=LlamaCppClient(profile(make_config))
        first=c1.render_chat_prompt(MESSAGES)
        report=BudgetReport(context_limit=16384,input_tokens=3,reserved_response_tokens=32,
                           safety_margin_tokens=16,required_tokens=51,non_context_tokens=0,
                           fits=True,exact=True,breakdown=[])
        request=c1.build_completion_request(first["prompt"],max_tokens=32,contract=CONTRACT,messages=MESSAGES)
        c1.verify_booked_dispatch(first["prompt"],first["prompt_protocol_sha256"],report,request)
        before=len(t.booking.calls)
        c2=LlamaCppClient(profile(make_config))
        second=c2.render_chat_prompt(MESSAGES)
        assert second["prompt_protocol_sha256"]==first["prompt_protocol_sha256"]
        assert t.booking.calls[before:]==[("POST","/apply-template"),("POST","/tokenize")]


def test_stale_model_identity_is_caught_at_fresh_dispatch(make_config):
    with CoreQ4Transport(factory=MetadataOnly) as t:
        c=LlamaCppClient(profile(make_config))
        result=c.render_chat_prompt(MESSAGES)
        report=BudgetReport(context_limit=16384,input_tokens=3,reserved_response_tokens=32,
                           safety_margin_tokens=16,required_tokens=51,non_context_tokens=0,
                           fits=True,exact=True,breakdown=[])
        request=c.build_completion_request(result["prompt"],max_tokens=32,contract=CONTRACT,messages=MESSAGES)
        t.booking.models_schedule=["before", "after"]
        with pytest.raises(ModelQ4MetadataError,match="metadata_prompt_protocol_changed"):
            c.verify_booked_dispatch(result["prompt"],result["prompt_protocol_sha256"],report,request)
        assert c._booked_protocol_snapshot is None



def test_compile_rejects_stale_supplied_capacity(make_config):
    with CoreQ4Transport(factory=MetadataOnly) as t:
        runtime = AgentRuntime(profile(make_config))
        with pytest.raises(ModelQ4MetadataError, match="metadata_context_budget_changed"):
            runtime._compile_context(None, assembly(), CONTRACT, minimum_output_tokens=32,
                context_limit_resolution=(32768, "booked_server_props:n_ctx"),
                include_prompt_instructions=False)


def test_booked_dispatch_binds_wire_and_budget(make_config):
    with CoreQ4Transport(factory=MetadataOnly) as t:
        c = LlamaCppClient(profile(make_config))
        rendering = c.render_chat_prompt(MESSAGES)
        p, h = rendering["prompt"], rendering["prompt_protocol_sha256"]
        report = BudgetReport(context_limit=16384,input_tokens=3,reserved_response_tokens=32,
                   safety_margin_tokens=16,required_tokens=51,non_context_tokens=0,
                   fits=True,exact=True,breakdown=[])
        request = c.build_completion_request(p,max_tokens=32,contract=CONTRACT,messages=MESSAGES)
        c.verify_booked_prompt_accounting(p,h,report)
        c.verify_booked_dispatch(p,h,report,request)
        for invalid in (
            replace(report,context_limit=32768),
            replace(report,input_tokens=4,required_tokens=52),
            replace(report,required_tokens=50),
            replace(report,exact=False),
            replace(report,reserved_response_tokens=16384,required_tokens=16403,fits=False),
        ):
            with pytest.raises(ModelQ4MetadataError):
                c.verify_booked_dispatch(p,h,invalid,request)
        for invalid in (
            {**request,"max_tokens":33},
            {**request,"messages":[{"role":"user","content":"changed"}]},
            {**request,"model":"other"},
            {**request,"chat_template_kwargs":{"enable_thinking":True}},
        ):
            with pytest.raises(ModelQ4MetadataError):
                c.verify_booked_dispatch(p,h,report,invalid)


def test_capacity_change_after_acquire_has_no_dispatch_or_sent_receipt(make_config):
    with CoreQ4Transport(factory=MetadataOnly) as t:
        cfg=profile(make_config)
        runtime=AgentRuntime(cfg)
        state=runtime.history.create(config_fingerprint=cfg.config_fingerprint(),
                    model_base_url=cfg.model.base_url,session_id="q4_queue_fixture")
        a=assembly()
        comp=runtime._compile_context(state,a,CONTRACT,minimum_output_tokens=32,
                    desired_output_tokens=32,include_prompt_instructions=False)
        runtime.history.record_event(state,"context_compiled",{"kind":"action","prompt_mode":"standard",
                                            "accounting":comp.accounting()})
        runtime._record_prompt_built(state,a,CONTRACT,comp.report)
        acquire=runtime.inference.acquire
        def change_capacity(*args,**kwargs):
            result=acquire(*args,**kwargs)
            assert result.status=="running"
            t.booking.capacity=8192
            return result
        runtime.inference.acquire=change_capacity
        with pytest.raises(ModelQ4MetadataError,match="metadata_prompt_protocol_changed"):
            runtime._execute_model_call(state,PreparedCall(a,comp.report,"standard",CONTRACT))
        rows=runtime.inference.list(session_id=state.session_id)
        events=runtime.history.read_history(state.session_id)
        assert len(rows)==1 and rows[0].status=="failed"
        assert runtime.preemption.active_call(state.session_id) is None
        assert not any(e.event_type=="model_request_sent" for e in events)
        terminal=[e for e in events if e.event_type=="inference_request_finished"]
        assert len(terminal)==1 and terminal[0].payload["status"]=="failed"
        assert not any(path=="/v1/chat/completions" for _,path in t.booking.calls)


class StableBooking(MetadataOnly):
    @contextlib.contextmanager
    def response(self,path,body=None,*,method,timeout):
        if path!="/v1/chat/completions":
            with super().response(path,body,method=method,timeout=timeout) as response:
                yield response
            return
        self.calls.append((method,path))
        self.wire_request=json.loads(body)
        chunks=[
            {"choices":[{"index":0,"delta":{"content":"{}"},"finish_reason":None}]},
            {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]},
            {"choices":[],"usage":{"prompt_tokens":self.count,"completion_tokens":2}},
        ]
        data=b"".join(b"data: "+json.dumps(x).encode()+b"\n\n" for x in chunks)+b"data: [DONE]\n\n"
        yield Reply(data)


def test_fresh_rerender_count_and_stable_completion(make_config):
    with CoreQ4Transport(factory=StableBooking) as t:
        cfg=profile(make_config)
        runtime=AgentRuntime(cfg)
        state=runtime.history.create(config_fingerprint=cfg.config_fingerprint(),
                    model_base_url=cfg.model.base_url,session_id="q4_stable_fixture")
        a=assembly()
        first=runtime._compile_context(state,a,CONTRACT,minimum_output_tokens=32,
                    desired_output_tokens=32,include_prompt_instructions=False)
        assert first.report.input_tokens==3
        t.booking.count=5
        b=assembly()
        second=runtime._compile_context(state,b,CONTRACT,minimum_output_tokens=32,
                    desired_output_tokens=32,include_prompt_instructions=False)
        assert b.prompt_text==a.prompt_text and second.report.input_tokens==5
        runtime.history.record_event(state,"context_compiled",{"kind":"action","prompt_mode":"standard",
                                            "accounting":second.accounting()})
        runtime._record_prompt_built(state,b,CONTRACT,second.report)
        completion=runtime._execute_model_call(state,PreparedCall(b,second.report,"standard",CONTRACT))
        assert completion.text=="{}" and completion.prompt_tokens==5 and completion.completion_tokens==2
        assert t.booking.wire_request["messages"]==runtime.client._booked_chat_messages(MESSAGES)
        rows=runtime.inference.list(session_id=state.session_id)
        events=runtime.history.read_history(state.session_id)
        assert len(rows)==1 and rows[0].status=="completed"
        assert runtime.preemption.active_call(state.session_id) is None
        assert len([e for e in events if e.event_type=="model_request_sent"])==1
        assert len([e for e in events if e.event_type=="inference_request_finished"])==1
