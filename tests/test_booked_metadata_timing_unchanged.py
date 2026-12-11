"""Same deterministic admitted task and observable calls on old and new builds."""
from dataclasses import asdict
import json

from swaag.core_q4 import CoreQ4Transport
from swaag.runtime import AgentRuntime, PreparedCall
from tests.test_booked_prompt_admission import StableBooking, CONTRACT, assembly
from tests.test_core_q4 import profile


def test_exact_booked_call_sequence_and_budget(make_config, tmp_path):
    with CoreQ4Transport(factory=StableBooking) as t:
        cfg=profile(make_config)
        rt=AgentRuntime(cfg)
        state=rt.history.create(config_fingerprint=cfg.config_fingerprint(),
                    model_base_url=cfg.model.base_url,session_id="timing_equivalence_fixture")
        a=assembly()
        comp=rt._compile_context(state,a,CONTRACT,minimum_output_tokens=32,
                    desired_output_tokens=32,include_prompt_instructions=False)
        compile_calls=list(t.booking.calls)
        rt.history.record_event(state,"context_compiled",{"kind":"action","prompt_mode":"standard",
                                        "accounting":comp.accounting()})
        rt._record_prompt_built(state,a,CONTRACT,comp.report)
        completed=rt._execute_model_call(state,PreparedCall(a,comp.report,"standard",CONTRACT))
        assert completed.text=="{}" and completed.prompt_tokens==3 and completed.completion_tokens==2
        history=rt.history.read_history(state.session_id)
        assert len([e for e in history if e.type=="model_request_sent"])==1
        assert t.booking.calls[-1]==("POST","/v1/chat/completions")
        assert sum(path=="/v1/chat/completions" for _,path in t.booking.calls)==1
        result={"compile_calls":compile_calls,"all_calls":t.booking.calls,
                "budget":asdict(comp.report),"wire_request":t.booking.wire_request,
                "completion":{"text":completed.text,"input":completed.prompt_tokens,
                              "output":completed.completion_tokens},
                "event_types":[e.type for e in history]}
        (tmp_path/"equivalence.json").write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
