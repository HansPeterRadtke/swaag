"""Exact prompt and compilation evidence must not be inferred from equal budgets."""
from dataclasses import asdict, replace
import copy
import json

import pytest

from swaag.core_q4 import CoreQ4Transport
from swaag.runtime import AgentRuntime, PreparedCall
from swaag.utils import sha256_text
from tests.test_booked_prompt_admission import StableBooking, CONTRACT, assembly
from tests.test_core_q4 import profile


def fixture(make_config, rt, cfg):
    state = rt.history.create(config_fingerprint=cfg.config_fingerprint(),
                              model_base_url=cfg.model.base_url,
                              session_id="context_identity_fixture")
    a = assembly()
    c = rt._compile_context(state, a, CONTRACT, minimum_output_tokens=32,
                            desired_output_tokens=32, include_prompt_instructions=False)
    return state, a, c


def record(rt, state, accounting):
    return rt.history.record_event(state, "context_compiled",
        {"kind":"action", "prompt_mode":"standard", "accounting":accounting})


@pytest.mark.parametrize("damage", ["other_prompt", "component_hash", "schema_hash",
                                    "non_context_tokens", "legacy_missing_hash",
                                    "boolean_token_count"])
def test_same_budget_does_not_authorize_wrong_compilation_reference(make_config, damage):
    with CoreQ4Transport(factory=StableBooking) as t:
        cfg = profile(make_config)
        rt = AgentRuntime(cfg)
        state, a, c = fixture(make_config, rt, cfg)
        exact = record(rt, state, c.accounting())
        if damage == "other_prompt":
            b = assembly()
            b.components[1].text = "Different source task evidence."
            b.prompt_text = "".join(x.text for x in b.components)
            other = rt._compile_context(state, b, CONTRACT, minimum_output_tokens=32,
                                        desired_output_tokens=32, include_prompt_instructions=False)
            # Fake resident has an exact fixed count; preserve the real
            # numeric accounting shape to isolate the provenance mismatch.
            bad = other.accounting()
            for k,v in c.accounting().items():
                if k not in ("serialized_prompt_sha256","serialized_prompt_chars","components",
                             "booked_metadata_timing"):
                    bad[k]=v
            assert bad["serialized_prompt_sha256"] != c.serialized_prompt_sha256
        else:
            bad = copy.deepcopy(c.accounting())
            if damage == "component_hash":
                bad["components"][1]["sha256"] = sha256_text("other evidence")
            elif damage == "schema_hash":
                bad["components"][-1]["sha256"] = sha256_text("other schema")
            elif damage == "non_context_tokens":
                bad["non_context_tokens"] += 1
            elif damage == "legacy_missing_hash":
                del bad["serialized_prompt_sha256"]
            else:
                bad["exact"] = 1
        decoy = record(rt, state, bad)
        rt._record_prompt_built(state, a, CONTRACT, c.report)
        p = PreparedCall(a,c.report,"standard",CONTRACT)
        link = rt._context_provenance_for_request(state,p)
        assert link["context_compiled"]["sequence"] == exact.sequence
        assert link["context_compiled"]["event_hash"] == exact.hash
        assert link["context_compiled"]["event_hash"] != decoy.hash
        # Observing history does not authorize inference.
        assert not any(path=="/v1/chat/completions" for _,path in t.booking.calls)
        assert rt.history.read_history(state.session_id)[decoy.sequence-1].hash==decoy.hash


def test_no_exact_compilation_reports_missing_reference_not_a_guess(make_config):
    with CoreQ4Transport(factory=StableBooking) as t:
        cfg=profile(make_config);rt=AgentRuntime(cfg)
        state,a,c=fixture(make_config,rt,cfg)
        bad=copy.deepcopy(c.accounting())
        bad["serialized_prompt_sha256"]=sha256_text("different serialized source")
        record(rt,state,bad)
        rt._record_prompt_built(state,a,CONTRACT,c.report)
        link=rt._context_provenance_for_request(state,PreparedCall(a,c.report,"standard",CONTRACT))
        assert link["context_compiled"] is None
        assert link["prompt_built"] is not None
        assert not any(path=="/v1/chat/completions" for _,path in t.booking.calls)


@pytest.mark.parametrize("damage", ["contract_name","prompt_bytes","role_ranges","components","artifacts"])
def test_prompt_reference_requires_exact_recorded_structure(make_config,damage):
    with CoreQ4Transport(factory=StableBooking) as t:
        cfg=profile(make_config);rt=AgentRuntime(cfg)
        state,a,c=fixture(make_config,rt,cfg)
        exact=record(rt,state,c.accounting())
        rt._record_prompt_built(state,a,CONTRACT,c.report)
        original=rt.history.read_history(state.session_id)[-1]
        bad=copy.deepcopy(original.payload)
        if damage=="contract_name":bad["contract"]="different_contract"
        elif damage=="prompt_bytes":bad["prompt"]="different bytes with copied hash"
        elif damage=="role_ranges":bad["message_ranges"]=[]
        elif damage=="components":bad["components"][0]["text"]="different bytes"
        else:bad["prompt_artifacts"]=[]
        decoy=rt.history.record_event(state,"prompt_built",bad)
        p=rt._context_provenance_for_request(state,PreparedCall(a,c.report,"standard",CONTRACT))
        assert p["prompt_built"]["event_hash"]==original.hash
        assert p["prompt_built"]["event_hash"]!=decoy.hash
        assert p["context_compiled"]["event_hash"]==exact.hash


def test_actual_booked_request_retains_exact_identity_and_budget(make_config):
    with CoreQ4Transport(factory=StableBooking) as t:
        cfg=profile(make_config);rt=AgentRuntime(cfg)
        state,a,c=fixture(make_config,rt,cfg)
        exact=record(rt,state,c.accounting())
        bad=copy.deepcopy(c.accounting())
        bad["serialized_prompt_sha256"]=sha256_text("same numerical budget, different content")
        decoy=record(rt,state,bad)
        rt._record_prompt_built(state,a,CONTRACT,c.report)
        result=rt._execute_model_call(state,PreparedCall(a,c.report,"standard",CONTRACT))
        assert result.text=="{}" and result.prompt_tokens==3
        events=rt.history.read_history(state.session_id)
        sent=[e for e in events if e.type=="model_request_sent"]
        assert len(sent)==1
        link=sent[0].payload["context_provenance"]
        assert link["context_compiled"]["event_hash"]==exact.hash
        assert link["context_compiled"]["event_hash"]!=decoy.hash
        assert sent[0].payload["budget_report"]==asdict(c.report)
        assert sum(path=="/v1/chat/completions" for _,path in t.booking.calls)==1


def test_clean_compilation_identity_is_preserved(make_config):
    with CoreQ4Transport(factory=StableBooking) as t:
        cfg=profile(make_config);rt=AgentRuntime(cfg)
        state,a,c=fixture(make_config,rt,cfg)
        exact=record(rt,state,c.accounting())
        rt._record_prompt_built(state,a,CONTRACT,c.report)
        link=rt._context_provenance_for_request(state,PreparedCall(a,c.report,"standard",CONTRACT))
        assert link["context_compiled"]["event_hash"]==exact.hash
        assert link["prompt_built"] is not None
