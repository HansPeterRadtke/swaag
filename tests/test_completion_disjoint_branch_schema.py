"""Portable disjoint completion contract never permits contradictory success."""
from __future__ import annotations

import json

import pytest

from swaag.grammar import (
    completion_evaluation_branch_contract,
    normalize_completion_evaluation_branch,
)
from swaag.prompts import PromptBuilder
from swaag.runtime import AgentRuntime
from swaag.tools.base import ToolValidationError, _validate_schema_value
from tests.test_agent_action_loop import FakeModelClient
from tests.test_completion_evaluation import _completed_action


def _validate(payload, sources=()):
    contract = completion_evaluation_branch_contract(sources)
    _validate_schema_value(payload, contract.json_schema, path="completion")
    return contract


def test_disjoint_contract_accepts_only_consistent_portable_decisions():
    correct = {"decision":{"complete":True,"reason":"Proved by the actual tools."}}
    contract = _validate(correct)
    assert contract.mode == "json_schema"
    assert contract.name == "completion_evaluation_branch_v1"
    assert contract.json_schema["required"] == ["decision"]
    assert contract.json_schema["additionalProperties"] is False
    branch = contract.json_schema["properties"]["decision"]["anyOf"]
    assert len(branch)==2
    assert branch[0]["properties"]["complete"]["enum"] == [True]
    assert "remaining_work" not in branch[0]["properties"]
    assert branch[1]["properties"]["complete"]["enum"] == [False]
    assert "remaining_work" in branch[1]["required"]
    assert normalize_completion_evaluation_branch(correct) == {
        "complete":True,"reason":"Proved by the actual tools.","remaining_work":[]}
    incomplete = {"decision":{"complete":False,"reason":"Missing readback.",
                              "remaining_work":["Read the actual output."]}}
    _validate(incomplete)
    assert normalize_completion_evaluation_branch(incomplete)["remaining_work"] == ["Read the actual output."]


@pytest.mark.parametrize("bad",[
    {"complete":True,"reason":"legacy flat", "remaining_work":[]},
    {"decision":{"complete":True,"reason":"incorrect", "remaining_work":[]}},
    {"decision":{"complete":True,"reason":"incorrect", "remaining_work":["No remaining work"]}},
    {"decision":{"complete":False,"reason":"missing required array"}},
    {"decision":{"complete":False,"reason":"wrong", "remaining_work":None}},
    {"decision":{"complete":True,"reason":"wrong boolean", "extra":"value"}},
    {"decision":{"complete":"true","reason":"wrong type"}},
    {"decision":{"complete":True,"reason":"okay"},"evidence_requests":[]},
])
def test_disjoint_schema_rejects_legacy_or_internally_contradictory_shapes(bad):
    with pytest.raises(ToolValidationError):_validate(bad)


def test_disjoint_inventory_preserves_exact_allowed_source_kind_id_pairs():
    sources = [("foreground_history","session:7"),("foreground_history","session:9"),
               ("runtime_telemetry","audit:1"),("foreground_history","session:7")]
    contract=completion_evaluation_branch_contract(sources)
    properties=contract.json_schema["properties"]
    assert set(properties)=={"decision","evidence_requests"}
    variants=properties["evidence_requests"]["items"]["anyOf"]
    assert len(variants)==2
    pairs={(kind,source_id) for variant in variants
           for kind in variant["properties"]["source_kind"]["enum"]
           for source_id in variant["properties"]["source_id"]["enum"]}
    assert pairs==set(sources)
    payload={"decision":{"complete":False,"reason":"Need exact source.","remaining_work":["Read evidence."]},
             "evidence_requests":[{"source_kind":"foreground_history","source_id":"session:9",
                                  "purpose":"Check original log.","literal_query":"event hash"}]}
    _validate(payload,sources)
    with pytest.raises(ToolValidationError):_validate({**payload,"evidence_requests":[{
        **payload["evidence_requests"][0],"source_kind":"runtime_telemetry","source_id":"session:9"}]},sources)
    with pytest.raises(ToolValidationError):_validate({"decision":{"complete":True,"reason":"no request array"}},sources)


def _runtime(make_config, tmp_path, result, **kwargs):
    cfg=make_config(runtime__completion_structured_decision_schema=True,
                    model__context_limit=32000,**kwargs)
    cfg.sessions.root=tmp_path/"sessions"
    runtime=AgentRuntime(cfg,model_client=FakeModelClient([json.dumps(result)]))
    state=runtime.create_or_load_session()
    verdict=runtime._evaluate_completion(state,original_request="Inspect exact source evidence.",
                                         selected_action=_completed_action(),tool_results=[])
    return runtime,state,verdict


def test_real_controller_accepts_disjoint_complete_but_keeps_raw_original(make_config,tmp_path):
    original={"decision":{"complete":True,"reason":"Checked exact original source."}}
    runtime,state,verdict=_runtime(make_config,tmp_path,original)
    assert verdict["complete"] is True
    assert verdict["remaining_work"] == []
    assert verdict["completion_claim_inconsistent"] is False
    assert verdict["completion_wire_contract"] == "disjoint_decision_branch_v1"
    events=runtime.history.read_history(state.session_id)
    reply=next(x for x in events if x.event_type=="model_response_received")
    assert json.loads(reply.payload["completion"]["text"]) == original
    assert any(x.event_type=="completion_evaluated" and x.payload["complete"] is True for x in events)
    request=next(x for x in events if x.event_type=="model_request_sent")
    assert request.payload["kind"] == "completion_evaluation"
    assert runtime.client.requests[-1]["contract"] == "completion_evaluation_branch_v1"


def test_real_controller_disjoint_incomplete_preserves_meaningful_work(make_config,tmp_path):
    original={"decision":{"complete":False,"reason":"Source not actually read.",
                          "remaining_work":["Read and verify source file."]}}
    runtime,state,verdict=_runtime(make_config,tmp_path,original)
    assert verdict["complete"] is False
    assert verdict["reason"] == "Source not actually read."
    assert verdict["remaining_work"] == ["Read and verify source file."]
    assert verdict["completion_wire_contract"] == "disjoint_decision_branch_v1"
    assert verdict["model_claimed_complete"] is False
    assert verdict["model_reported_remaining_work"] == ["Read and verify source file."]
    prompts=[e for e in runtime.history.read_history(state.session_id) if e.event_type=="prompt_built"]
    assert prompts and any(x["name"]=="completion_disjoint_wire_contract" for x in prompts[-1].payload["components"])


def test_legacy_default_and_minimal_single_responsibility_are_unchanged(make_config,tmp_path):
    cfg=make_config(runtime__completion_structured_decision_schema=False,model__context_limit=32000)
    cfg.sessions.root=tmp_path/"legacy"
    runtime=AgentRuntime(cfg,model_client=FakeModelClient(['{"complete":true,"reason":"good","remaining_work":[]}']))
    state=runtime.create_or_load_session()
    verdict=runtime._evaluate_completion(state,original_request="Check",selected_action=_completed_action(),tool_results=[])
    assert verdict["complete"] is True and verdict["completion_wire_contract"] == "legacy_flat_completion_v1"
    cfg=make_config(runtime__completion_structured_decision_schema=True,
                    model__max_semantic_responsibilities_per_call=1,model__context_limit=32000)
    cfg.sessions.root=tmp_path/"minimal"
    runtime=AgentRuntime(cfg,model_client=FakeModelClient(['{"complete":true}']))
    state=runtime.create_or_load_session()
    verdict=runtime._evaluate_completion(state,original_request="Check",selected_action=_completed_action(),tool_results=[])
    assert verdict["complete"] is True and verdict["completion_wire_contract"] == "single_boolean_v1"


def test_entire_turn_with_disjoint_branch_model_result_finishes_and_preserves_history(make_config,tmp_path):
    from tests.test_agent_action_loop import _action
    cfg=make_config(runtime__completion_structured_decision_schema=True,
                    runtime__completion_evaluation_enabled=True,
                    model__context_limit=32000,
                    runtime__max_completion_rejections=2)
    cfg.sessions.root=tmp_path/"sessions"
    success={"decision":{"complete":True,"reason":"Exact original source and tool receipts match."}}
    client=FakeModelClient([_action(message="Inspected the requested output."),json.dumps(success)])
    runtime=AgentRuntime(cfg,model_client=client)
    outcome=runtime.run_turn("Explain the actual user task and verified result.")
    assert "Inspected" in outcome.assistant_text
    assert len(client.requests)==2
    recorded=runtime.history.read_history(outcome.session_id)
    assert [event.payload["complete"] for event in recorded if event.event_type=="completion_evaluated"] == [True]
    assert not [event for event in recorded if event.event_type=="completion_rejected"]
    assert sum(event.event_type=="turn_finished" for event in recorded)==1
    model_receipts=[e.payload["completion"]["text"] for e in recorded if e.event_type=="model_response_received"]
    assert json.loads(model_receipts[-1])==success


def test_completion_disjoint_controller_rejects_json_from_wrong_branch_before_acceptance(make_config,tmp_path):
    cfg=make_config(runtime__completion_structured_decision_schema=True,
                    model__context_limit=32000,
                    runtime__max_validation_recovery_cycles=1)
    cfg.sessions.root=tmp_path/"sessions"
    bad=json.dumps({"decision":{"complete":True,"reason":"No evidence", "remaining_work":["No remaining work"]}})
    runtime=AgentRuntime(cfg,model_client=FakeModelClient([bad,bad]))
    state=runtime.create_or_load_session()
    try:
        outcome=runtime._evaluate_completion(state, original_request="Check source.",
                                              selected_action=_completed_action(),tool_results=[])
    except Exception as error:
        assert "schema" in str(error).lower() or "anyOf" in str(error) or "validation" in str(error).lower()
    else:
        assert outcome["complete"] is False
    recorded=runtime.history.read_history(state.session_id)
    assert not any(e.event_type=="completion_evaluated" and e.payload["complete"] for e in recorded)


def test_disjoint_mode_can_be_selected_through_actual_toml_config():
    from swaag.config import load_config
    config = load_config(env={
        "SWAAG__RUNTIME__COMPLETION_STRUCTURED_DECISION_SCHEMA": "true",
    })
    assert config.runtime.completion_structured_decision_schema is True
    disabled = load_config(env={
        "SWAAG__RUNTIME__COMPLETION_STRUCTURED_DECISION_SCHEMA": "false",
    })
    assert disabled.runtime.completion_structured_decision_schema is False


def test_completion_disjoint_schema_does_not_introduce_nonportable_json_keywords():
    from swaag.schema_portability import assert_portable_json_schema
    original = completion_evaluation_branch_contract([
        ("foreground_history", "session:8"),
        ("runtime_telemetry", "audit:2"),
    ]).json_schema
    assert_portable_json_schema(original, schema_name="completion_evaluation_branch_v1")
    forbidden = {"if", "then", "else", "maxItems", "const", "oneOf", "allOf"}
    def visit(value):
        if isinstance(value, dict):
            assert not forbidden.intersection(value)
            for item in value.values():visit(item)
        elif isinstance(value, list):
            for item in value:visit(item)
    visit(original)


def test_disjoint_outcome_preserves_source_linked_evidence_reexpansion(make_config,tmp_path):
    from swaag.environment.artifacts import TextArtifactStore
    from swaag.types import Message
    cfg=make_config(runtime__completion_structured_decision_schema=True,model__context_limit=18000)
    cfg.sessions.root=tmp_path/"sessions"
    client=FakeModelClient([])
    runtime=AgentRuntime(cfg,model_client=client)
    state=runtime.create_or_load_session()
    marker="source-backed-structural-review-marker-20261128"
    artifact=TextArtifactStore(cfg.sessions.root,state.session_id).create(
        "The exact authorized evidence confirms: " + marker + "\n",kind="test_stdout")
    runtime.history.record_event(state,"artifact_created",{
        "artifact_id":artifact.artifact_id,"kind":artifact.kind,
        "size_chars":artifact.size_chars,"sha256":artifact.sha256})
    output={"stdout":"bounded preview omitted the decisive marker",
            "stdout_artifact_id":artifact.artifact_id,
            "stdout_sha256":artifact.sha256}
    event=runtime.history.record_event(state,"tool_result",{
        "tool_name":"run_tests","raw_input":{"command":["test"]},
        "validated_input":{"command":["test"]},"output":output,
    })
    runtime._record_message(state,Message(role="tool",name="run_tests",
        content="run_tests returned bounded preview",created_at="t",
        metadata={"output":output,"source_event_sequence":event.sequence,
            "source_event_hash":event.hash,"source_event_type":event.event_type,
            "source_event_session_id":state.session_id,"source_event_references":[]}))
    def decide(payload):
        properties=payload["json_schema"]["properties"]
        if marker not in payload["prompt"]:
            assert "evidence_requests" in properties
            return json.dumps({
                "decision":{"complete":False,"reason":"Need original exact artifact.",
                            "remaining_work":["Retrieve the exact source evidence first."]},
                "evidence_requests":[{
                    "source_kind":"text_artifact","source_id":artifact.artifact_id,
                    "purpose":"Validate the underlying original test result.",
                    "literal_query":marker,
                }],
            })
        confirmed={"decision":{"complete":True,"reason":"Exact source event and artifact agree."}}
        if "evidence_requests" in properties:
            confirmed["evidence_requests"] = []
        return json.dumps(confirmed)
    client.responses=[decide,decide]
    outcome=runtime._evaluate_completion(state,original_request="Verify the original source evidence before completion.",
                                         selected_action=_completed_action(),tool_results=[])
    assert len(client.requests)==2
    assert outcome["complete"] is True
    assert outcome["completion_wire_contract"]=="disjoint_decision_branch_v1"
    assert outcome["remaining_work"]==[]
    assert len(outcome["reexpanded_evidence_sources"])==1
    assert outcome["reexpanded_evidence_sources"][0]["source_id"]==artifact.artifact_id
    history=runtime.history.read_history(state.session_id)
    assert sum(e.event_type=="completion_evidence_reexpanded" for e in history)==1
    raw=[json.loads(e.payload["completion"]["text"])
         for e in history if e.event_type=="model_response_received"]
    assert raw[0]["decision"]["complete"] is False and len(raw[0]["evidence_requests"])==1
    assert raw[1]["decision"]["complete"] is True
