"""Hard budget decisions stay exact; fitting-only attribution is diagnostic."""
from dataclasses import asdict, replace

import pytest

from swaag.context_compiler import ContextCompiler
from swaag.core_q4 import CoreQ4Transport
from swaag.model import ModelQ4MetadataError
from swaag.runtime import AgentRuntime
from swaag.tokens import CountResult, build_fitting_budget_from_exact_prompt
from swaag.types import BudgetReport, BudgetComponentReport, ContractSpec, PromptAssembly, PromptComponent
from tests.test_booked_prompt_admission import MetadataOnly, assembly, CONTRACT
from tests.test_core_q4 import profile
from tests.test_telemetry import _telemetry_fixture, _collect_metrics

SCHEMA={"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"],"additionalProperties":False}
def make_assembly(parts=None):
    if parts is None:
        parts=[PromptComponent(name="wrapper",text="<w>"),
               PromptComponent(name="system",text="system text "),
               PromptComponent(name="empty",text=""),
               PromptComponent(name="history",text="previous evidence "),
               PromptComponent(name="user",text="current request "),
               PromptComponent(name="suffix",text="</w>"),
               PromptComponent(name="external_schema",text="{grammar}",include_in_context=False)]
    return PromptAssembly(kind="action",prompt_mode="standard",
        prompt_text="".join(p.text for p in parts if p.include_in_context),components=parts)

class Counter:
    def __init__(self, *, full=None, count=None, exact=True):
        self.full=full; self.count=count; self.exact=exact
        self.calls=[]
    def count_text(self,text):
        self.calls.append(text)
        if self.full is not None and text==self.full:
            return CountResult(self.count,self.exact,"provider_full")
        return CountResult(len(text),True,"scalar_fixture")

def hard(report):
    return {k:v for k,v in asdict(report).items() if k!="breakdown"}

@pytest.mark.parametrize("limit,full_count,minimum,desired",[
    (1000,75,32,200),(310,75,32,500),(172,75,32,500),
    (171,75,32,500),(75,75,32,200),(1000,120,400,250),
    (1000,2,32,200),
])
def test_same_hard_admission_and_exact_overflow_behavior(make_config,limit,full_count,minimum,desired):
    cfg=make_config(context__safety_margin_tokens=10,
                    budget_policy__structured_output_json_floor_tokens=20)
    a=make_assembly()
    c=ContractSpec("fixture","json_schema",SCHEMA)
    old=Counter(full=a.prompt_text,count=full_count)
    new=Counter(full=a.prompt_text,count=full_count)
    opts=dict(minimum_output_tokens=minimum,desired_output_tokens=desired,context_limit=limit)
    original=ContextCompiler(cfg).compile(a,c,old,**opts)
    result=ContextCompiler(cfg).compile(a,c,new,diagnostic_fitting_breakdown=True,**opts)
    assert hard(original.report)==hard(result.report)
    assert original.minimum_output_tokens==result.minimum_output_tokens
    assert original.structured_output_floor_tokens==result.structured_output_floor_tokens
    assert original.desired_output_tokens==result.desired_output_tokens
    if original.report.fits:
        assert result.component_accounting=="proportional_fitting_diagnostic"
        assert result.accounting()["component_accounting"]==result.component_accounting
        rows=[x for x in result.report.breakdown if x.include_in_context]
        assert sum(x.tokens for x in rows)==full_count
        assert all(x.tokens>=0 and x.exact is False for x in rows)
        assert next(x for x in rows if x.name=="empty").tokens==0
        assert [x for x in result.report.breakdown if not x.include_in_context]==[x for x in original.report.breakdown if not x.include_in_context]
        prefixes=[]; text=""
        for p in a.components:
            if p.include_in_context:
                text+=p.text
                if text!=a.prompt_text:prefixes.append(text)
        assert not set(prefixes)&set(new.calls)
        # The default fitting path now uses the same exact-full-prompt fast
        # path as diagnostic mode, so neither side should issue prefix counts.
        assert not set(prefixes)&set(old.calls)
        assert set(new.calls)==set(old.calls)
    else:
        assert result.component_accounting=="prefix_difference"
        assert result.report==original.report
        assert set(new.calls)==set(old.calls)

def test_exact_boundary_and_one_token_overflow(make_config):
    cfg=make_config(context__safety_margin_tokens=10)
    a=make_assembly()
    c=ContractSpec("free","text",None)
    for limit in (117,116):
        opts=dict(minimum_output_tokens=32,desired_output_tokens=500,context_limit=limit)
        r=ContextCompiler(cfg).compile(a,c,Counter(full=a.prompt_text,count=75),
            diagnostic_fitting_breakdown=True,**opts)
        assert r.report.required_tokens==117
        assert r.report.fits is (limit==117)
        assert r.component_accounting==("proportional_fitting_diagnostic" if limit==117 else "prefix_difference")

def test_single_component_exact_and_empty_zero(make_config):
    cfg=make_config()
    for text,count in (("x",5),("",0)):
        a=make_assembly([PromptComponent(name="only",text=text)])
        r=ContextCompiler(cfg).compile(a,ContractSpec("free","text",None),
            Counter(full=text,count=count),minimum_output_tokens=32,context_limit=1000,
            diagnostic_fitting_breakdown=True)
        assert r.report.fits and r.report.input_tokens==count
        assert r.report.breakdown[0].exact and r.report.breakdown[0].tokens==count

def test_estimated_complete_count_does_not_enter_diagnostic_path(make_config):
    cfg=make_config()
    a=make_assembly()
    old=ContextCompiler(cfg).compile(a,ContractSpec("free","text",None),
        Counter(full=a.prompt_text,count=75,exact=False),context_limit=1000)
    new=ContextCompiler(cfg).compile(a,ContractSpec("free","text",None),
        Counter(full=a.prompt_text,count=75,exact=False),context_limit=1000,
        diagnostic_fitting_breakdown=True)
    assert new.report==old.report and not new.report.exact
    assert new.component_accounting=="prefix_difference"

@pytest.mark.parametrize("count",[0,-1,True,3.5,"7",None])
def test_invalid_exact_total_is_rejected(make_config,count):
    a=make_assembly()
    with pytest.raises(ValueError,match="Invalid provider token count"):
        ContextCompiler(make_config()).compile(a,ContractSpec("free","text",None),
            Counter(full=a.prompt_text,count=count),context_limit=1000,diagnostic_fitting_breakdown=True)

def test_helper_refuses_overflow_or_inexact():
    parts=[PromptComponent(name="a",text="test"),PromptComponent(name="b",text=" more")]
    for total,match in ((CountResult(90,True,"native"),"overflowing"),
                        (CountResult(10,False,"estimate"),"requires an exact")):
        with pytest.raises(ValueError,match=match):
            build_fitting_budget_from_exact_prompt(Counter(),parts,100,
                prompt_count=total,reserved_response_tokens=12,safety_margin_tokens=1)

def test_changed_complete_count_is_rejected(make_config):
    a=make_assembly()
    class Changed(Counter):
        def count_text(self,text):
            r=super().count_text(text)
            if text==self.full and self.calls.count(text)>1:
                return CountResult(r.tokens+1,True,"changed")
            return r
    with pytest.raises(ValueError,match="does not exactly reproduce"):
        ContextCompiler(make_config()).compile(a,ContractSpec("free","text",None),
            Changed(full=a.prompt_text,count=75),minimum_output_tokens=32,context_limit=1000,
            diagnostic_fitting_breakdown=True)

def test_actual_booked_compiler_keeps_fresh_accounting_and_avoids_prefix_requests(make_config):
    with CoreQ4Transport(factory=MetadataOnly) as t:
        cfg=profile(make_config)
        runtime=AgentRuntime(cfg)
        state=runtime.history.create(config_fingerprint=cfg.config_fingerprint(),
                    model_base_url=cfg.model.base_url,session_id="fitting_accounting_fixture")
        a=assembly()
        result=runtime._compile_context(state,a,CONTRACT,minimum_output_tokens=32,
                    desired_output_tokens=32,include_prompt_instructions=False)
        assert result.component_accounting=="proportional_fitting_diagnostic"
        assert result.report.exact and result.report.input_tokens==3 and result.report.fits
        scalar=sum(x==("POST","/tokenize") for x in t.booking.calls)
        # Only the native full render needs provider tokenization. Both the
        # synthetic output-floor sample and out-of-band grammar are conservative
        # local diagnostics/reservations.
        assert scalar==1,t.booking.calls
        assert all(not x.exact for x in result.report.breakdown if x.include_in_context)
        assert not any(path=="/v1/chat/completions" for _,path in t.booking.calls)
        t.booking.count=5
        b=assembly()
        r2=runtime._compile_context(state,b,CONTRACT,minimum_output_tokens=32,
                    desired_output_tokens=32,include_prompt_instructions=False)
        assert b.prompt_text==a.prompt_text and r2.report.input_tokens==5
        assert r2.report.exact
        # The final native count is not taken from the old text hash cache.
        t.booking.capacity=8192
        artifact=next(x for x in b.prompt_artifacts if x.source=="prompt_protocol:server_chat_template")
        req=runtime.client.build_completion_request(b.prompt_text,max_tokens=r2.report.reserved_response_tokens,contract=CONTRACT,
                    messages=runtime._assembly_chat_messages(b))
        with pytest.raises(ModelQ4MetadataError,match="metadata_prompt_protocol_changed"):
            runtime.client.verify_booked_dispatch(b.prompt_text,artifact.sha256,r2.report,req)

def test_component_telemetry_discloses_estimation_even_when_total_exact():
    telemetry,exporter,reader,tracer,meter=_telemetry_fixture()
    try:
        report=BudgetReport(context_limit=100,input_tokens=20,reserved_response_tokens=30,
            safety_margin_tokens=10,required_tokens=60,non_context_tokens=2,fits=True,exact=True,
            breakdown=[BudgetComponentReport(name="estimated",category="history",tokens=20,
                exact=False,include_in_context=True,optional=False),
                BudgetComponentReport(name="grammar",category="constraint_schema",tokens=2,
                exact=True,include_in_context=False,optional=False)])
        telemetry.record_context_compilation(call_kind="action",context_limit_source="fixture",report=report)
        metrics=_collect_metrics(reader)
        points=[p for m in metrics.values() for p in getattr(m.data,"data_points",[])
                if p.attributes.get("swaag.context.token.type")=="component"]
        assert {p.attributes["swaag.context.component.category"]:p.attributes["swaag.context.component.exact"] for p in points}=={"history":False,"constraint_schema":True}
        assert all(p.attributes["swaag.context.exact"] for p in points)
    finally:
        meter.shutdown()
        tracer.shutdown()
