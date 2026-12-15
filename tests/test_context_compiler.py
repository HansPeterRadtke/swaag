from __future__ import annotations

from swaag.context_compiler import ContextCompiler
from swaag.grammar import agent_action_contract
from swaag.tokens import ConservativeEstimator
from swaag.types import ContractSpec, PromptAssembly, PromptComponent


from swaag.tokens import ExactTokenCounter
def test_context_compiler_accounts_named_components_and_output_reserve(make_config):
    config = make_config(model__context_limit=4096)
    compiler = ContextCompiler(config)
    assembly = PromptAssembly(
        kind="action",
        prompt_mode="standard",
        prompt_text="system user",
        components=[
            PromptComponent(name="system", category="system_prompt", text="system "),
            PromptComponent(name="history", category="history", text="user"),
        ],
    )
    result = compiler.compile(
        assembly,
        agent_action_contract([]),
        ConservativeEstimator(chars_per_token=1.0),
        minimum_output_tokens=200,
    )
    accounting = result.accounting()
    assert accounting["reserved_response_tokens"] >= 200
    assert accounting["available_input_tokens"] == (
        accounting["context_limit"]
        - accounting["reserved_response_tokens"]
        - accounting["safety_margin_tokens"]
    )
    assert {item["name"] for item in accounting["components"]} >= {"system", "history", "constraint_schema"}


def test_context_compiler_reports_exact_overflow_tokens(make_config):
    config = make_config(model__context_limit=256)
    compiler = ContextCompiler(config)
    assembly = PromptAssembly(
        kind="action",
        prompt_mode="standard",
        prompt_text="x" * 1000,
        components=[PromptComponent(name="huge", text="x" * 1000)],
    )
    result = compiler.compile(
        assembly,
        agent_action_contract([]),
        ConservativeEstimator(chars_per_token=1.0),
        minimum_output_tokens=64,
    )
    assert not result.report.fits
    assert result.overflow_tokens == result.report.required_tokens - result.report.context_limit


def test_estimated_counting_uses_percentage_safety(make_config):
    config = make_config(model__context_limit=10000, context__safety_margin_tokens=64)
    compiler = ContextCompiler(config)
    assembly = PromptAssembly(
        kind="action",
        prompt_mode="standard",
        prompt_text="x" * 100,
        components=[PromptComponent(name="input", text="x" * 100)],
    )
    result = compiler.compile(
        assembly,
        agent_action_contract([]),
        ConservativeEstimator(chars_per_token=1.0),
        minimum_output_tokens=200,
    )
    assert result.report.safety_margin_tokens > 64


def test_exact_serialized_count_with_estimated_fragments_uses_fixed_safety(make_config):
    from swaag.tokens import CountResult
    class ProviderCounter:
        def count_text(self, text):
            return CountResult(tokens=len(text), exact=text == 'system user', strategy='provider')
    config = make_config(model__context_limit=10000, context__safety_margin_tokens=64)
    assembly = PromptAssembly(kind='action', prompt_mode='standard', prompt_text='system user',
        components=[PromptComponent(name='system', text='system '),
                    PromptComponent(name='user', text='user')])
    result = ContextCompiler(config).compile(assembly, agent_action_contract([]), ProviderCounter(),
                                             minimum_output_tokens=200)
    assert result.report.input_tokens == len('system user')
    assert result.report.exact is True
    assert result.report.safety_margin_tokens == 64
    assert result.report.breakdown[0].exact is False


def test_full_fidelity_input_not_rejected_only_for_desired_output_ratio(make_config):
    config = make_config(model__context_limit=1000, context__safety_margin_tokens=10)
    compiler = ContextCompiler(config)
    class Exact:
        def count_text(self, text):
            from swaag.tokens import CountResult

            return CountResult(tokens=len(text), exact=True, strategy="test_exact")

    assembly = PromptAssembly(
        kind="action",
        prompt_mode="standard",
        prompt_text="x" * 600,
        components=[PromptComponent(name="input", text="x" * 600)],
    )
    result = compiler.compile(
        assembly,
        agent_action_contract([]),
        Exact(),
        minimum_output_tokens=100,
    )
    assert result.report.fits
    assert result.report.input_tokens == 600
    assert result.report.safety_margin_tokens == 10
    assert result.report.reserved_response_tokens <= 390
    assert result.context_limit_source == "configured"


def test_per_call_desired_output_is_soft_and_accounted(make_config):
    config = make_config(
        model__context_limit=1000,
        context__safety_margin_tokens=10,
        budget_policy__structured_output_json_floor_tokens=20,
    )
    compiler = ContextCompiler(config)
    contract = ContractSpec(
        name="test_output",
        mode="json_schema",
        json_schema={
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
    )

    class Exact:
        def count_text(self, text):
            from swaag.tokens import CountResult

            return CountResult(tokens=len(text), exact=True, strategy="test_exact")

    roomy = compiler.compile(
        PromptAssembly(
            kind="tool_result_projection",
            prompt_mode="lean",
            prompt_text="x" * 100,
            components=[PromptComponent(name="input", text="x" * 100)],
        ),
        contract,
        Exact(),
        minimum_output_tokens=50,
        desired_output_tokens=400,
    )
    assert roomy.report.reserved_response_tokens == 400
    assert roomy.accounting()["desired_output_tokens"] == 400

    pressured = compiler.compile(
        PromptAssembly(
            kind="tool_result_projection",
            prompt_mode="lean",
            prompt_text="x" * 800,
            components=[PromptComponent(name="input", text="x" * 800)],
        ),
        contract,
        Exact(),
        minimum_output_tokens=100,
        desired_output_tokens=400,
    )
    assert pressured.report.fits
    assert pressured.report.input_tokens == 800
    assert pressured.report.reserved_response_tokens == 190
    assert pressured.desired_output_tokens == 400


def test_live_context_limit_override_is_authoritative(make_config):
    config = make_config(model__context_limit=2048, context__safety_margin_tokens=10)
    compiler = ContextCompiler(config)
    class Exact:
        def count_text(self, text):
            from swaag.tokens import CountResult

            return CountResult(tokens=len(text), exact=True, strategy="test_exact")

    assembly = PromptAssembly(
        kind="action",
        prompt_mode="standard",
        prompt_text="x" * 3000,
        components=[PromptComponent(name="input", text="x" * 3000)],
    )
    result = compiler.compile(
        assembly,
        agent_action_contract([]),
        Exact(),
        minimum_output_tokens=100,
        context_limit=4096,
        context_limit_source="server_props:n_ctx",
    )
    assert result.report.context_limit == 4096
    assert result.report.fits
    assert result.context_limit_source == "server_props:n_ctx"


def test_unbounded_schema_content_does_not_inflate_required_output(make_config):
    config = make_config(
        model__context_limit=1000,
        budget_policy__structured_output_json_floor_tokens=20,
    )
    compiler = ContextCompiler(config)
    assembly = PromptAssembly(
        kind="action",
        prompt_mode="standard",
        prompt_text="x" * 100,
        components=[PromptComponent(name="input", text="x" * 100)],
    )

    no_tools = compiler.compile(
        assembly,
        agent_action_contract([]),
        ConservativeEstimator(chars_per_token=1.0),
        minimum_output_tokens=30,
    )
    many_tools = compiler.compile(
        assembly,
        agent_action_contract(
            [
                (
                    f"tool_{index}",
                    "description",
                    {
                        "type": "object",
                        "properties": {"value": {"type": "string"}},
                        "required": ["value"],
                        "additionalProperties": False,
                    },
                )
                for index in range(20)
            ]
        ),
        ConservativeEstimator(chars_per_token=1.0),
        minimum_output_tokens=30,
    )

    # A valid action may contain an empty tool-call list, so schema breadth is
    # grammar overhead, not a deterministic generated-output requirement.
    assert many_tools.structured_output_floor_tokens == no_tools.structured_output_floor_tokens


def test_context_limit_is_not_silently_inflated_to_policy_floor(make_config):
    config = make_config(
        model__context_limit=128,
        budget_policy__structured_output_json_floor_tokens=20,
        context__safety_margin_tokens=5,
    )
    compiler = ContextCompiler(config)
    assembly = PromptAssembly(
        kind="action",
        prompt_mode="standard",
        prompt_text="x" * 80,
        components=[PromptComponent(name="input", text="x" * 80)],
    )
    result = compiler.compile(
        assembly,
        agent_action_contract([]),
        ConservativeEstimator(chars_per_token=1.0),
        minimum_output_tokens=40,
    )

    assert result.report.context_limit == 128
    assert not result.report.fits


def test_context_compiler_fails_closed_on_unaccounted_serialized_prompt_material(make_config):
    import pytest

    config = make_config(model__context_limit=4096)
    compiler = ContextCompiler(config)
    assembly = PromptAssembly(
        kind="action",
        prompt_mode="standard",
        prompt_text="accounted HIDDEN",
        components=[PromptComponent(name="accounted", text="accounted")],
    )
    with pytest.raises(ValueError, match="not exactly represented"):
        compiler.compile(
            assembly,
            agent_action_contract([]),
            ConservativeEstimator(chars_per_token=1.0),
            minimum_output_tokens=64,
        )


def test_context_compiler_records_serialized_component_hashes_and_sizes(make_config):
    from swaag.utils import sha256_text

    config = make_config(model__context_limit=4096)
    compiler = ContextCompiler(config)
    components = [
        PromptComponent(name="system", category="system_prompt", text="SYS"),
        PromptComponent(name="retrieved_evidence", category="retrieved", text="EVIDENCE"),
        PromptComponent(name="protocol_frame", category="wrapper", text="END"),
    ]
    assembly = PromptAssembly(
        kind="action",
        prompt_mode="standard",
        prompt_text="".join(component.text for component in components),
        components=components,
    )
    result = compiler.compile(
        assembly,
        agent_action_contract([]),
        ConservativeEstimator(chars_per_token=1.0),
        minimum_output_tokens=64,
    )
    accounting = result.accounting()
    assert accounting["serialized_prompt_chars"] == len(assembly.prompt_text)
    assert accounting["serialized_prompt_sha256"] == sha256_text(assembly.prompt_text)
    serialized = [item for item in accounting["components"] if item["include_in_context"]]
    assert [item["index"] for item in serialized] == [0, 1, 2]
    assert [item["name"] for item in serialized] == [
        "system",
        "retrieved_evidence",
        "protocol_frame",
    ]
    assert [item["chars"] for item in serialized] == [3, 8, 3]
    assert [item["sha256"] for item in serialized] == [
        sha256_text("SYS"),
        sha256_text("EVIDENCE"),
        sha256_text("END"),
    ]
    schema = next(item for item in accounting["components"] if item["name"] == "constraint_schema")
    assert schema["include_in_context"] is False
    assert schema["chars"] > 0
    assert len(schema["sha256"]) == 64


def test_evidence_projection_uses_compact_contract_specific_output_floor(make_config):
    from swaag.grammar import evidence_projection_contract, completion_evaluation_contract

    config = make_config(model__context_limit=2048)
    compiler = ContextCompiler(config)
    counter = ExactTokenCounter(lambda text: len(text.split()) if text.strip() else 0)
    assembly = PromptAssembly(
        kind="evidence_projection",
        prompt_mode="lean",
        components=[PromptComponent(name="prompt", category="prompt", text="tiny evidence")],
        prompt_text="tiny evidence",
        prompt_artifacts=[],
        metadata={},
    )
    evidence = compiler.compile(
        assembly,
        evidence_projection_contract(),
        counter,
        minimum_output_tokens=16,
        desired_output_tokens=64,
        context_limit=2048,
    )
    assert evidence.structured_output_floor_tokens == 32
    assert evidence.report.reserved_response_tokens == 64

    completion = compiler.compile(
        PromptAssembly(
            kind="completion_evaluation",
            prompt_mode="lean",
            components=[PromptComponent(name="prompt", category="prompt", text="tiny completion")],
            prompt_text="tiny completion",
            prompt_artifacts=[],
            metadata={},
        ),
        completion_evaluation_contract([]),
        counter,
        minimum_output_tokens=16,
        desired_output_tokens=64,
        context_limit=2048,
    )
    assert completion.structured_output_floor_tokens >= config.budget_policy.structured_output_json_floor_tokens


def test_compiler_exact_remote_input_total_has_honest_nonnegative_component_estimates(make_config):
    from swaag.tokens import CountResult
    full = ("system prompt " * 350) + ("user request " * 230) + "<end/>"
    fragments = [PromptComponent(name="system", text="system prompt " * 350),
                 PromptComponent(name="user", text="user request " * 230),
                 PromptComponent(name="generation", text="<end/>")]
    class Native:
        def count_text(self, text):
            if text == full: return CountResult(920, True, "native_provider")
            return ConservativeEstimator().count_text(text)
    cfg=make_config(model__context_limit=10000, context__safety_margin_tokens=64)
    assembly=PromptAssembly(kind="action",prompt_mode="standard",prompt_text=full,
                            components=fragments)
    compilation=ContextCompiler(cfg).compile(assembly,agent_action_contract([]), Native(),
                                           minimum_output_tokens=300)
    rows=[c for c in compilation.report.breakdown if c.include_in_context]
    assert compilation.report.input_tokens == 920
    assert compilation.report.exact
    assert compilation.report.safety_margin_tokens == 64
    assert sum(x.tokens for x in rows) == 920
    assert all(x.tokens >= 0 and not x.exact for x in rows)

def test_exact_full_prompt_fast_path_avoids_prefix_tokenizer_calls(make_config):
    from swaag.types import ContractSpec, PromptAssembly, PromptComponent
    from swaag.tokens import CountResult

    class FullOnlyCounter:
        def __init__(self, full):
            self.full = full
            self.calls = []
        def count_text(self, text):
            self.calls.append(text)
            if text == self.full:
                return CountResult(12, True, "provider_full_prompt")
            if text == "{}":
                return CountResult(1, True, "provider_scalar")
            raise AssertionError(f"unexpected prefix tokenization: {text!r}")

    config = make_config(model__context_limit=4096)
    compiler = ContextCompiler(config)
    components = [
        PromptComponent(name="system", category="system_prompt", text="system "),
        PromptComponent(name="user", category="current_user", text="request"),
    ]
    full = "".join(x.text for x in components)
    counter = FullOnlyCounter(full)
    compilation = compiler.compile(
        PromptAssembly(kind="action", prompt_text=full, components=components, prompt_mode="standard"),
        ContractSpec(name="test", mode="json_schema", json_schema={}),
        counter,
        minimum_output_tokens=64,
        desired_output_tokens=128,
        context_limit=4096,
    )
    assert compilation.report.input_tokens == 12
    assert compilation.report.exact is True
    assert compilation.component_accounting == "proportional_fitting_diagnostic"
    assert counter.calls.count(full) == 2
    assert all(call in {full, "{}"} for call in counter.calls)


def test_exact_full_prompt_overflow_retains_detailed_prefix_path(make_config):
    from swaag.types import ContractSpec, PromptAssembly, PromptComponent
    from swaag.tokens import CountResult

    class CountingCounter:
        def __init__(self):
            self.calls = []
        def count_text(self, text):
            self.calls.append(text)
            return CountResult(len(text), True, "exact")

    config = make_config(model__context_limit=32)
    compiler = ContextCompiler(config)
    components = [
        PromptComponent(name="a", category="history", text="a" * 20),
        PromptComponent(name="b", category="current_user", text="b" * 20),
    ]
    full = "".join(x.text for x in components)
    counter = CountingCounter()
    compilation = compiler.compile(
        PromptAssembly(kind="action", prompt_text=full, components=components, prompt_mode="standard"),
        ContractSpec(name="test", mode="json_schema", json_schema={}),
        counter,
        minimum_output_tokens=1,
        desired_output_tokens=1,
        context_limit=32,
    )
    assert compilation.report.fits is False
    assert "a" * 20 in counter.calls
    assert full in counter.calls
