"""Optional first JSON action reserve prevents unbounded output headroom.

The source evidence remains full fidelity. No model is called. The default
behavior is preserved unless the caller explicitly opts into a limit.
"""
from __future__ import annotations

from types import SimpleNamespace
import pytest

from swaag.grammar import agent_action_contract
from swaag.runtime import AgentRuntime
from tests.test_agent_action_loop import FakeModelClient


def _prepare(make_config,tmp_path,desired):
    config=make_config(
        model__context_limit=262144,
        context__initial_action_desired_output_tokens=desired,
    )
    config.sessions.root=tmp_path/f"sessions_{desired}"
    runtime=AgentRuntime(config, model_client=FakeModelClient([]))
    state=runtime.create_or_load_session()
    original="Inspect the real source, including this unique and exact user instruction."
    pending=["Preserve full original history without deleting any source events."]
    prepared=runtime._prepare_action_call(
        state,
        original_request=original,
        pending_messages=pending,
        tool_specs=[],
        contract=agent_action_contract([]),
        validation_feedback="",
    )
    assert original in prepared.assembly.prompt_text
    assert pending[0] in prepared.assembly.prompt_text
    assert isinstance(prepared.report.exact, bool)  # Accuracy is explicitly disclosed.
    assert prepared.report.fits
    return runtime,prepared


def test_default_action_output_reserve_retains_original_desired_ratio(make_config,tmp_path):
    _,prep=_prepare(make_config,tmp_path,0)
    assert prep.assembly.kind == "action"
    assert prep.report.context_limit==262144
    assert prep.report.reserved_response_tokens >= 75000


def test_explicit_opt_in_caps_first_action_only_without_truncating_user_context(make_config,tmp_path):
    runtime,prep=_prepare(make_config,tmp_path,2048)
    assert prep.assembly.kind == "action"
    assert prep.report.reserved_response_tokens==2048
    assert prep.report.input_tokens>0
    assert prep.report.required_tokens==(
        prep.report.input_tokens+prep.report.reserved_response_tokens+prep.report.safety_margin_tokens
    )
    # A genuinely exhausted result can still request more output via the
    # existing evidence-triggered output-starvation recovery, rather than
    # silently claiming that the first desired cap is a universal hard floor.
    mock=SimpleNamespace(assembly=SimpleNamespace(kind="action"),
                         report=SimpleNamespace(reserved_response_tokens=2048,
                                                context_limit=262144,safety_margin_tokens=64))
    assert runtime._expanded_output_minimum(mock)>2048


def test_explicit_desired_lower_than_schema_floor_never_excludes_required_output(make_config,tmp_path):
    _,prep=_prepare(make_config,tmp_path,128)
    assert prep.report.reserved_response_tokens>=256


@pytest.mark.parametrize('bad',[-1,-50,1,64,127])
def test_invalid_action_desired_output_config_fails_closed(bad):
    from swaag.config import load_config
    with pytest.raises(ValueError,match='initial_action_desired_output_tokens'):
        load_config(env={
            'SWAAG__CONTEXT__INITIAL_ACTION_DESIRED_OUTPUT_TOKENS':str(bad),
        })


def test_unrelated_semantic_calls_not_capped_by_action_override(make_config,tmp_path):
    config=make_config(model__context_limit=262144,
                       context__initial_action_desired_output_tokens=2048)
    config.sessions.root=tmp_path/'separate_kind'
    runtime=AgentRuntime(config,model_client=FakeModelClient([]))
    state=runtime.create_or_load_session()
    def build(messages,components,projections,mode):
        assembly=runtime.prompts.build_agent_action_prompt(
            messages, [], original_request='A larger independent semantic operation.',
            pending_user_messages=[], prompt_mode=mode,
            context_components=components, validation_feedback='',
            tool_result_projections=projections,
        )
        assembly.kind='semantic_summary'
        return assembly
    prep=runtime._prepare_action_call(
        state,original_request='A larger independent semantic operation.',
        pending_messages=[], tool_specs=[], contract=agent_action_contract([]),
        validation_feedback='',assembly_builder=build,
    )
    assert prep.assembly.kind=='semantic_summary'
    assert prep.report.reserved_response_tokens>2048
