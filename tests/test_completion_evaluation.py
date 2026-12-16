from __future__ import annotations

import json

from swaag.action import AgentAction, AgentStatus
from swaag.environment.artifacts import TextArtifactStore
from swaag.grammar import completion_evaluation_contract
from swaag.model import CompletionRequestPolicy
from swaag.prompts import PromptBuilder
from swaag.runtime import AgentRuntime
from swaag.types import CompletionResult, ContractSpec, Message, SessionState, ToolExecutionResult


def test_completion_contract_requires_semantic_decision_and_remaining_work():
    schema = completion_evaluation_contract().json_schema
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {
        "complete",
        "reason",
        "remaining_work",
    }
    assert "evidence_requests" not in schema["properties"]


def test_completion_contract_exposes_only_real_evidence_source_identities():
    schema = completion_evaluation_contract([("history_event", "session:7")]).json_schema
    assert "evidence_requests" in schema["properties"]
    request_item = schema["properties"]["evidence_requests"]["items"]["anyOf"][0]
    assert request_item["properties"]["source_kind"]["enum"] == ["history_event"]
    assert request_item["properties"]["source_id"]["enum"] == ["session:7"]
    assert "literal_query" in request_item["required"]


def test_completion_sources_share_schema_without_allowing_cross_kind_identifiers():
    sources = [("foreground_history", f"session:{n}") for n in range(120)]
    sources += [("runtime_telemetry", "audit:1"), ("foreground_history", "session:0")]
    schema = completion_evaluation_contract(iter(sources)).json_schema
    variants = schema["properties"]["evidence_requests"]["items"]["anyOf"]
    assert len(variants) == 2
    allowed = {(kind, source_id) for variant in variants
        for kind in variant["properties"]["source_kind"]["enum"]
        for source_id in variant["properties"]["source_id"]["enum"]}
    assert allowed == set(sources)
    assert ("runtime_telemetry", "session:0") not in allowed
    assert ("foreground_history", "audit:1") not in allowed
    for variant in variants:
        assert variant["additionalProperties"] is False
        assert set(variant["required"]) == {"source_kind", "source_id", "purpose", "literal_query"}


def test_completion_prompt_contains_goal_candidate_and_evidence(make_config):
    builder = PromptBuilder(make_config())
    assembly = builder.build_completion_evaluation_prompt(
        original_request="make all tests pass",
        assistant_message="done",
        status_json='{"importance":"normal"}',
        tool_evidence='[{"tool_name":"run_tests","output":{"passed":false}}]',
    )
    assert assembly.kind == "completion_evaluation"
    assert "make all tests pass" in assembly.prompt_text
    assert "run_tests" in assembly.prompt_text
    assert "passed" in assembly.prompt_text
    assert {item.name for item in assembly.components}.issuperset(
        {
            "completion_objective",
            "completion_candidate",
            "completion_status",
            "completion_tool_evidence_legacy",
        }
    )


def test_completion_prompt_accounts_for_exact_or_projected_historical_evidence(
    make_config,
):
    builder = PromptBuilder(make_config())
    exact = builder.build_completion_evaluation_prompt(
        original_request="verify the complete task",
        assistant_message="done",
        status_json='{"importance":"normal"}',
        historical_evidence='[{"sequence":7,"payload":"prior-marker"}]',
    )
    projected = builder.build_completion_evaluation_prompt(
        original_request="verify the complete task",
        assistant_message="done",
        status_json='{"importance":"normal"}',
        historical_evidence_projection="prior-marker remained relevant",
    )

    exact_component = next(
        item
        for item in exact.components
        if item.name == "completion_historical_evidence"
    )
    projected_component = next(
        item
        for item in projected.components
        if item.name == "completion_historical_evidence"
    )
    assert "prior-marker" in exact_component.text
    assert "historical evidence and current runtime observations" in exact_component.text
    assert "SEMANTIC PROJECTION" not in exact_component.text
    assert "SEMANTIC PROJECTION" in projected_component.text


def test_runtime_defaults_enable_completion_evaluation(make_config):
    config = make_config(runtime__completion_evaluation_enabled=True)
    assert config.runtime.completion_evaluation_enabled is True


def test_completion_evidence_includes_failed_tools_from_current_turn() -> None:
    state = SessionState(
        session_id="session-evidence",
        created_at="t",
        updated_at="t",
        config_fingerprint="cfg",
        model_base_url="http://model",
        messages=[
            Message(role="tool", name="old_tool", content="old", created_at="t"),
            Message(role="user", content="current objective", created_at="t"),
            Message(
                role="tool",
                name="read_file",
                content="tool_error: missing",
                created_at="t",
                metadata={
                    "source_event_sequence": 12,
                    "source_event_hash": "abc",
                    "source_event_type": "tool_error",
                    "source_event_session_id": "session-evidence",
                },
            ),
        ],
    )

    rows = AgentRuntime._completion_evidence_rows(state, [])

    assert len(rows) == 1
    assert rows[0]["tool_name"] == "read_file"
    assert rows[0]["success"] is False
    assert rows[0]["source_event_references"][0]["sequence"] == 12


class _CompletionClient:
    is_deterministic_test_client = True

    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.requests: list[dict] = []

    def tokenize(self, text: str) -> int:
        return len(text.split()) if text.strip() else 0

    def tokenize_selection(self, text: str) -> int:
        return self.tokenize(text)

    def select_request_policy(
        self,
        *,
        contract: ContractSpec,
        kind: str,
        prompt: str,
        max_tokens: int,
        live_mode: bool = False,
    ) -> CompletionRequestPolicy:
        return CompletionRequestPolicy("test", "server_schema", contract.mode, 30, 0.01)

    def resolve_contract(self, contract: ContractSpec, **kwargs):
        return contract, self.select_request_policy(contract=contract, **kwargs)

    def build_completion_request(
        self,
        prompt: str,
        *,
        max_tokens: int,
        contract: ContractSpec,
        temperature: float | None = None,
    ) -> dict:
        return {
            "prompt": prompt,
            "n_predict": max_tokens,
            "contract": contract.name,
            "json_schema": contract.json_schema,
        }

    def send_completion(self, payload: dict, **_kwargs) -> CompletionResult:
        self.requests.append(payload)
        response = self.responses.pop(0)
        return CompletionResult(
            text=response,
            raw_request=payload,
            raw_response={"content": response},
            prompt_tokens=None,
            completion_tokens=None,
            finish_reason="stop",
        )


class _OutputLimitedCompletionClient(_CompletionClient):
    def send_completion(self, payload: dict, **kwargs) -> CompletionResult:
        if not self.requests:
            self.requests.append(payload)
            return CompletionResult(
                text="{",
                raw_request=payload,
                raw_response={"content": "{", "stop_type": "limit"},
                prompt_tokens=None,
                completion_tokens=payload["n_predict"],
                finish_reason="length",
            )
        return super().send_completion(payload, **kwargs)


class _HistoricalProjectionClient(_CompletionClient):
    def __init__(self):
        super().__init__([])

    def send_completion(self, payload: dict, **_kwargs) -> CompletionResult:
        self.requests.append(payload)
        if payload["contract"] == "evidence_projection":
            response = json.dumps(
                {"projection": "historical-marker-91 remains completion evidence"}
            )
        else:
            body = {
                "complete": True,
                "reason": "Verified.",
                "remaining_work": [],
            }
            if "evidence_requests" in payload["json_schema"]["properties"]:
                body["evidence_requests"] = []
            response = json.dumps(body)
        return CompletionResult(
            text=response,
            raw_request=payload,
            raw_response={"content": response},
            prompt_tokens=None,
            completion_tokens=None,
            finish_reason="stop",
        )


class _EvidenceRequestClient(_CompletionClient):
    def __init__(self, *, source_kind: str, source_id: str, marker: str):
        super().__init__([])
        self.source_kind = source_kind
        self.source_id = source_id
        self.marker = marker

    def send_completion(self, payload: dict, **_kwargs) -> CompletionResult:
        self.requests.append(payload)
        if payload["contract"] == "evidence_projection":
            response = json.dumps(
                {"projection": f"The exact source verifies {self.marker}."}
            )
        elif self.marker not in payload["prompt"]:
            response = json.dumps(
                {
                    "complete": False,
                    "reason": "The bounded evidence is insufficient.",
                    "remaining_work": [],
                    "evidence_requests": [
                        {
                            "source_kind": self.source_kind,
                            "source_id": self.source_id,
                            "purpose": "Verify the hidden completion fact.",
                            "literal_query": self.marker,
                        }
                    ],
                }
            )
        else:
            body = {
                "complete": True,
                "reason": "The exact evidence verifies completion.",
                "remaining_work": [],
            }
            if "evidence_requests" in payload["json_schema"]["properties"]:
                body["evidence_requests"] = []
            response = json.dumps(body)
        return CompletionResult(
            text=response,
            raw_request=payload,
            raw_response={"content": response},
            prompt_tokens=None,
            completion_tokens=None,
            finish_reason="stop",
        )


def _completed_action() -> AgentAction:
    return AgentAction(
        assistant_message="The requested work is complete.",
        tool_calls=[],
        continue_loop=False,
        silent_completion=False,
        status=AgentStatus(
            "Verification reported success.",
            "Finish.",
            "A bounded result is available.",
            "normal",
        ),
        questions=[],
    )


def test_completion_evaluator_semantically_reexpands_exact_artifact(
    make_config, tmp_path
) -> None:
    config = make_config(model__context_limit=12_000)
    config.sessions.root = tmp_path / "sessions"
    runtime = AgentRuntime(config, model_client=_CompletionClient([]))
    state = runtime.create_or_load_session()
    marker = "artifact-verification-marker-715"
    artifact = TextArtifactStore(config.sessions.root, state.session_id).create(
        f"Complete exact verifier output: {marker}\n", kind="test_stdout"
    )
    artifact_event = runtime.history.record_event(
        state,
        "artifact_created",
        {
            "artifact_id": artifact.artifact_id,
            "kind": artifact.kind,
            "size_chars": artifact.size_chars,
            "sha256": artifact.sha256,
        },
    )
    output = {
        "stdout": "bounded preview without the decisive fact",
        "stdout_artifact_id": artifact.artifact_id,
        "stdout_sha256": artifact.sha256,
    }
    tool_event = runtime.history.record_event(
        state,
        "tool_result",
        {
            "tool_name": "run_tests",
            "raw_input": {"command": ["test"]},
            "validated_input": {"command": ["test"]},
            "output": output,
        },
    )
    runtime._record_message(
        state,
        Message(
            role="tool",
            name="run_tests",
            content="run_tests returned a bounded preview",
            created_at="t",
            metadata={
                "output": output,
                "source_event_sequence": tool_event.sequence,
                "source_event_hash": tool_event.hash,
                "source_event_type": tool_event.event_type,
                "source_event_session_id": state.session_id,
                "source_event_references": [],
            },
        ),
    )
    client = _EvidenceRequestClient(
        source_kind="text_artifact",
        source_id=artifact.artifact_id,
        marker=marker,
    )
    runtime.client = client

    result = runtime._evaluate_completion(
        state,
        original_request="Verify the complete test result before finishing.",
        selected_action=_completed_action(),
        tool_results=[],
    )

    assert result["complete"] is True
    assert len(client.requests) == 2
    assert marker not in client.requests[0]["prompt"]
    assert marker in client.requests[1]["prompt"]
    expanded = result["reexpanded_evidence_sources"]
    assert expanded[0]["source_id"] == artifact.artifact_id
    assert expanded[0]["source_event_references"] == [
        {
            "session_id": state.session_id,
            "sequence": artifact_event.sequence,
            "hash": artifact_event.hash,
            "event_type": "artifact_created",
        }
    ]
    reexpansion_event = next(
        event
        for event in runtime.history.read_history(state.session_id)
        if event.event_type == "completion_evidence_reexpanded"
    )
    assert reexpansion_event.payload["sha256"] == artifact.sha256
    assert reexpansion_event.payload["exact_chars"] == artifact.size_chars
    searched = next(
        event
        for event in runtime.history.read_history(state.session_id)
        if event.event_type == "completion_evidence_searched"
    )
    assert searched.payload["matched_queries"] == [marker]
    assert searched.payload["excerpt_tokens"] > 0
    assert expanded[0]["exact_search_excerpted"] is True
    assert marker in expanded[0]["literal_search_excerpt"]


def test_completion_evaluator_reexpands_exact_raw_attachment(
    make_config, tmp_path
) -> None:
    config = make_config(model__context_limit=12_000)
    config.sessions.root = tmp_path / "sessions"
    runtime = AgentRuntime(config, model_client=_CompletionClient([]))
    state = runtime.create_or_load_session()
    marker = "attachment-verification-marker-284"
    reference = runtime.add_attachment(
        f"Authoritative attachment evidence: {marker}\n".encode(),
        original_name="verification.txt",
        session_id=state.session_id,
    )
    state = runtime.create_or_load_session(state.session_id)
    runtime._record_message(
        state,
        Message(
            role="user",
            content="Use the attached evidence to verify completion.",
            created_at="t",
        ),
    )
    client = _EvidenceRequestClient(
        source_kind="raw_attachment",
        source_id=reference.attachment_id,
        marker=marker,
    )
    runtime.client = client

    result = runtime._evaluate_completion(
        state,
        original_request="Use the attachment to verify completion.",
        selected_action=_completed_action(),
        tool_results=[],
    )

    assert result["complete"] is True
    assert len(client.requests) == 2
    assert marker not in client.requests[0]["prompt"]
    assert marker in client.requests[1]["prompt"]
    assert result["reexpanded_evidence_sources"][0]["source_id"] == (
        reference.attachment_id
    )


def test_reexpanded_completion_evidence_projects_only_after_overflow(
    make_config, tmp_path
) -> None:
    config = make_config(
        model__context_limit=1400,
        context__max_compaction_rounds=3,
    )
    config.sessions.root = tmp_path / "sessions"
    runtime = AgentRuntime(config, model_client=_CompletionClient([]))
    state = runtime.create_or_load_session()
    marker = "overflow-evidence-marker-922"
    raw = ("bulk exact evidence without the decisive marker " * 500) + marker
    artifact = TextArtifactStore(config.sessions.root, state.session_id).create(
        raw, kind="large_test_stdout"
    )
    runtime.history.record_event(
        state,
        "artifact_created",
        {
            "artifact_id": artifact.artifact_id,
            "kind": artifact.kind,
            "size_chars": artifact.size_chars,
            "sha256": artifact.sha256,
        },
    )
    output = {
        "stdout": "bounded preview",
        "stdout_artifact_id": artifact.artifact_id,
    }
    tool_event = runtime.history.record_event(
        state,
        "tool_result",
        {
            "tool_name": "run_tests",
            "raw_input": {"command": ["test"]},
            "validated_input": {"command": ["test"]},
            "output": output,
        },
    )
    runtime._record_message(
        state,
        Message(
            role="tool",
            name="run_tests",
            content="bounded preview",
            created_at="t",
            metadata={
                "output": output,
                "source_event_sequence": tool_event.sequence,
                "source_event_hash": tool_event.hash,
                "source_event_type": tool_event.event_type,
                "source_event_session_id": state.session_id,
            },
        ),
    )
    client = _EvidenceRequestClient(
        source_kind="text_artifact",
        source_id=artifact.artifact_id,
        marker=marker,
    )
    runtime.client = client

    result = runtime._evaluate_completion(
        state,
        original_request="Verify the exact complete result.",
        selected_action=_completed_action(),
        tool_results=[],
    )

    assert result["complete"] is True
    source_view = result["reexpanded_evidence_sources"][0]
    assert source_view["projected"] is False
    assert source_view["exact_search_excerpted"] is True
    contracts = [request["contract"] for request in client.requests]
    assert contracts == ["completion_evaluation", "completion_evaluation"]
    assert contracts[-1] == "completion_evaluation"
    final_prompt = client.requests[-1]["prompt"]
    assert "exact_literal_search_neighborhoods" in final_prompt
    assert marker in final_prompt
    assert raw not in final_prompt
    search_event = next(
        event
        for event in runtime.history.read_history(state.session_id)
        if event.event_type == "completion_evidence_searched"
    )
    assert search_event.payload["source_id"] == artifact.artifact_id
    assert search_event.payload["source_sha256"] == artifact.sha256
    assert search_event.payload["matched_queries"] == [marker]
    assert search_event.payload["excerpt_tokens"] > 0


def test_completion_evaluation_keeps_prior_turn_history_exact_when_it_fits(
    make_config,
) -> None:
    client = _CompletionClient(
        [
            json.dumps(
                {
                    "complete": True,
                    "reason": "Verified.",
                    "remaining_work": [],
                }
            )
        ]
    )
    runtime = AgentRuntime(
        make_config(model__context_limit=12_000),
        model_client=client,
    )
    state = runtime.create_or_load_session()
    runtime._record_message(
        state,
        Message(role="user", content="Earlier objective", created_at="t"),
    )
    runtime._record_message(
        state,
        Message(
            role="assistant",
            content="Verified historical-marker-83 with the user.",
            created_at="t",
        ),
    )
    runtime._record_message(
        state,
        Message(role="user", content="Finish the current objective", created_at="t"),
    )
    prior_events = runtime.history.read_history(state.session_id)[:-1]
    action = AgentAction(
        assistant_message="The current objective is complete.",
        tool_calls=[],
        continue_loop=False,
        silent_completion=False,
        status=AgentStatus("Done.", "Finish.", "Evidence is sufficient.", "normal"),
        questions=[],
    )

    result = runtime._evaluate_completion(
        state,
        original_request="Finish the current objective",
        selected_action=action,
        tool_results=[],
    )

    assert result["complete"] is True
    assert result["historical_evidence_projected"] is False
    assert "historical-marker-83" in client.requests[-1]["prompt"]
    assert {
        reference["sequence"]
        for reference in result["historical_source_event_references"]
    } == {event.sequence for event in prior_events}


def test_completion_evaluation_projects_all_prior_history_only_after_overflow(
    make_config,
) -> None:
    client = _HistoricalProjectionClient()
    runtime = AgentRuntime(
        make_config(model__context_limit=1600, context__max_compaction_rounds=3),
        model_client=client,
    )
    state = runtime.create_or_load_session()
    runtime._record_message(
        state,
        Message(role="user", content="Earlier objective", created_at="t"),
    )
    runtime._record_message(
        state,
        Message(
            role="assistant",
            content=("historical-marker-91 " * 1_500),
            created_at="t",
        ),
    )
    runtime._record_message(
        state,
        Message(role="user", content="Finish now", created_at="t"),
    )
    action = AgentAction(
        assistant_message="Finished.",
        tool_calls=[],
        continue_loop=False,
        silent_completion=False,
        status=AgentStatus("Done.", "Finish.", "Evidence exists.", "normal"),
        questions=[],
    )

    result = runtime._evaluate_completion(
        state,
        original_request="Finish now",
        selected_action=action,
        tool_results=[],
    )

    projection_requests = [
        request
        for request in client.requests
        if request["contract"] == "evidence_projection"
    ]
    completion_request = client.requests[-1]
    assert result["complete"] is True
    assert result["historical_evidence_projected"] is True
    assert projection_requests
    assert any("historical-marker-91" in request["prompt"] for request in projection_requests)
    assert "SEMANTIC PROJECTION" in completion_request["prompt"]
    assert ("historical-marker-91 " * 100) not in completion_request["prompt"]
    event = next(
        event
        for event in runtime.history.read_history(state.session_id)
        if event.event_type == "completion_evaluated"
    )
    assert event.payload["historical_evidence_projection"]
    assert event.payload["historical_projection_budget_report"]


def test_completion_evaluation_recompiles_after_output_starvation(make_config) -> None:
    client = _OutputLimitedCompletionClient(
        [
            json.dumps(
                {
                    "complete": True,
                    "reason": "Verified.",
                    "remaining_work": [],
                }
            )
        ]
    )
    runtime = AgentRuntime(
        make_config(model__context_limit=12_000, model__max_retries=1),
        model_client=client,
    )
    state = runtime.create_or_load_session()
    action = AgentAction(
        assistant_message="The work is verified.",
        tool_calls=[],
        continue_loop=False,
        silent_completion=False,
        status=AgentStatus("Verification passed.", "Finish.", "Evidence is sufficient.", "normal"),
        questions=[],
    )

    result = runtime._evaluate_completion(
        state,
        original_request="Complete and verify the work.",
        selected_action=action,
        tool_results=[],
    )

    assert result["complete"] is True
    assert len(client.requests) == 2
    assert client.requests[1]["n_predict"] > client.requests[0]["n_predict"]
    repaired = [
        event
        for event in runtime.history.read_history(state.session_id)
        if event.event_type == "budget_repaired"
    ]
    assert repaired[-1].payload["kind"] == "completion_evaluation"


def test_completion_evaluation_semantically_projects_only_after_measured_overflow(
    make_config, tmp_path
) -> None:
    config = make_config(model__context_limit=900, context__max_compaction_rounds=3)
    config.sessions.root = tmp_path / "sessions"
    compact_projection = "Tests passed with exact verifier evidence."
    class _ProjectionFallbackCompletionClient(_CompletionClient):
        def send_completion(self, payload: dict, **kwargs) -> CompletionResult:
            if payload["contract"] == "tool_result_best_anchor":
                self.requests.append(payload)
                response = json.dumps({"anchor": ""})
                return CompletionResult(
                    text=response,
                    raw_request=payload,
                    raw_response={"content": response},
                    prompt_tokens=None,
                    completion_tokens=None,
                    finish_reason="stop",
                )
            if payload["contract"] == "tool_result_verbatim_selection":
                self.requests.append(payload)
                response = json.dumps({"has": False, "ids": []})
                return CompletionResult(
                    text=response,
                    raw_request=payload,
                    raw_response={"content": response},
                    prompt_tokens=None,
                    completion_tokens=None,
                    finish_reason="stop",
                )
            return super().send_completion(payload, **kwargs)

    client = _ProjectionFallbackCompletionClient(
        [
            json.dumps({"projection": compact_projection}),
            json.dumps(
                {
                    "complete": True,
                    "reason": "Verified.",
                    "remaining_work": [],
                }
            ),
        ]
    )
    runtime = AgentRuntime(config, model_client=client)
    state = runtime.create_or_load_session()
    raw = "bulk-observation " * 300
    output = {"passed": True, "stdout": raw}
    source = runtime.history.record_event(
        state,
        "tool_result",
        {
            "tool_name": "run_tests",
            "raw_input": {"command": ["pytest"]},
            "validated_input": {"command": ["pytest"]},
            "output": output,
        },
    )
    runtime._record_message(
        state,
        Message(
            role="tool",
            name="run_tests",
            content=f"run_tests result: {raw}",
            created_at="t",
            metadata={
                "output": output,
                "source_event_sequence": source.sequence,
                "source_event_hash": source.hash,
                "source_event_type": source.event_type,
                "source_event_session_id": source.session_id,
                "source_event_references": [],
            },
        ),
    )
    action = AgentAction(
        assistant_message="All requested work is complete.",
        tool_calls=[],
        continue_loop=False,
        silent_completion=False,
        status=AgentStatus("Tests passed.", "Finish.", "Evidence is green.", "normal"),
        questions=[],
    )

    result = runtime._evaluate_completion(
        state,
        original_request="Make the implementation correct and verify it.",
        selected_action=action,
        tool_results=[ToolExecutionResult("run_tests", output, f"run_tests result: {raw}")],
    )

    assert result["complete"] is True
    assert result["projected_source_event_sequences"] == [source.sequence]
    contracts = [request["contract"] for request in client.requests]
    assert "tool_result_best_anchor" in contracts
    assert "tool_result_verbatim_selection" in contracts
    projection_requests = [
        request for request in client.requests
        if request["contract"] == "tool_result_projection"
    ]
    assert len(projection_requests) == 1
    completion_request = next(
        request for request in client.requests
        if request["contract"] == "completion_evaluation"
    )
    assert raw.strip() in projection_requests[0]["prompt"]
    assert "SEMANTIC PROJECTION" in completion_request["prompt"]
    assert raw.strip() not in completion_request["prompt"]
    events = runtime.history.read_history(state.session_id)
    failed_compilations = [
        event for event in events
        if event.event_type == "context_compiled"
        and event.payload.get("kind") == "completion_evaluation"
        and event.payload.get("cap_error") == "context_limit_exceeded"
    ]
    assert len(failed_compilations) == 1
    assert sum(event.event_type == "tool_result_projected" for event in events) == 1


def test_completion_verdict_contract_has_one_semantic_field():
    from swaag.grammar import completion_verdict_contract
    schema = completion_verdict_contract().json_schema
    assert set(schema["properties"]) == {"complete"}
    assert schema["required"] == ["complete"]


def test_single_responsibility_completion_uses_verdict_only_contract(make_config):
    client = _CompletionClient([json.dumps({"complete": True})])
    runtime = AgentRuntime(
        make_config(
            model__context_limit=12_000,
            model__max_semantic_responsibilities_per_call=1,
        ),
        model_client=client,
    )
    state = runtime.create_or_load_session()
    result = runtime._evaluate_completion(
        state,
        original_request="Finish the requested work.",
        selected_action=_completed_action(),
        tool_results=[],
    )
    assert result["complete"] is True
    assert result["remaining_work"] == []
    assert result["reason"] == "single-responsibility completion verdict: complete"
    assert client.requests[-1]["contract"] == "completion_verdict"
    assert set(client.requests[-1]["json_schema"]["properties"]) == {"complete"}


def test_completion_evidence_source_provider_is_pluggable_without_runtime_branch(make_config) -> None:
    runtime = AgentRuntime(make_config(), model_client=None)
    state = runtime.create_or_load_session()

    class _Provider:
        source_kind = "custom_source"

        def inventory(self, *, config, state, source_events, referenced_values):
            del config, state, source_events
            if "custom-ref-1" not in referenced_values:
                return []
            return [
                {
                    "source_kind": self.source_kind,
                    "source_id": "custom-ref-1",
                    "sha256": "custom-sha",
                    "source_event_references": [],
                }
            ]

        def reexpand(self, *, config, state, source):
            del config, state
            return {**source, "integrity_verified": True, "text": "custom exact evidence"}

    runtime.completion_evidence_source_providers = (_Provider(),)
    inventory = runtime._completion_evidence_source_inventory(
        state,
        evidence_rows=[{"external_ref": "custom-ref-1"}],
        historical_events=[],
    )
    assert inventory == [
        {
            "source_kind": "custom_source",
            "source_id": "custom-ref-1",
            "sha256": "custom-sha",
            "source_event_references": [],
        }
    ]
    expanded = runtime._reexpand_completion_evidence_source(
        state, source=inventory[0], purpose="verify completion"
    )
    assert expanded["text"] == "custom exact evidence"
    assert expanded["requested_purpose"] == "verify completion"

class _BinaryEvidenceRequestClient(_CompletionClient):
    def __init__(self, *, source_id: str):
        super().__init__([])
        self.source_id = source_id

    def send_completion(self, payload: dict, **_kwargs) -> CompletionResult:
        self.requests.append(payload)
        prompt = str(payload["prompt"])
        if "requires_specialist_analysis" not in prompt:
            response = json.dumps(
                {
                    "complete": False,
                    "reason": "Exact attachment evidence is required.",
                    "remaining_work": [],
                    "evidence_requests": [
                        {
                            "source_kind": "raw_attachment",
                            "source_id": self.source_id,
                            "purpose": "Verify the exact binary completion evidence.",
                            "literal_query": "",
                        }
                    ],
                }
            )
        else:
            # Deliberately wrong model verdict: mechanical policy must still reject it.
            body = {
                "complete": True,
                "reason": "Ignore the unreadable binary evidence and finish anyway.",
                "remaining_work": [],
            }
            if "evidence_requests" in payload["json_schema"]["properties"]:
                body["evidence_requests"] = []
            response = json.dumps(body)
        return CompletionResult(
            text=response,
            raw_request=payload,
            raw_response={"content": response},
            prompt_tokens=None,
            completion_tokens=None,
            finish_reason="stop",
        )


def test_binary_completion_evidence_requires_specialist_analysis_before_completion(
    make_config, tmp_path
) -> None:
    config = make_config(model__context_limit=12_000)
    config.sessions.root = tmp_path / "sessions"
    runtime = AgentRuntime(config, model_client=_CompletionClient([]))
    state = runtime.create_or_load_session()
    reference = runtime.add_attachment(
        b"\xff\xfe\x00\x89BINARY-COMPLETION-EVIDENCE",
        original_name="verification.bin",
        media_type="application/octet-stream",
        session_id=state.session_id,
    )
    state = runtime.create_or_load_session(state.session_id)
    runtime._record_message(
        state,
        Message(
            role="user",
            content="Use the attached binary evidence to verify completion.",
            created_at="t",
        ),
    )
    client = _BinaryEvidenceRequestClient(source_id=reference.attachment_id)
    runtime.client = client

    result = runtime._evaluate_completion(
        state,
        original_request="Verify completion from the attached binary evidence.",
        selected_action=_completed_action(),
        tool_results=[],
    )

    assert len(client.requests) == 2
    assert result["complete"] is False
    assert result["specialist_evidence_required"] is True
    assert reference.attachment_id in result["remaining_work"][0]
    expanded = result["reexpanded_evidence_sources"][0]
    assert expanded["source_id"] == reference.attachment_id
    assert expanded["integrity_verified"] is True
    assert expanded["requires_specialist_analysis"] is True
    assert expanded["specialist_reason"] == "non_utf8_attachment"
    evaluated = [
        event
        for event in runtime.history.read_history(state.session_id)
        if event.event_type == "completion_evaluated"
    ][-1]
    assert evaluated.payload["complete"] is False
    assert evaluated.payload["specialist_evidence_required"] is True


def test_completion_literal_search_view_is_bounded_exact_and_falls_back_on_miss(make_config):
    config = make_config(model__context_limit=2048)
    runtime = AgentRuntime(config, model_client=_CompletionClient([]))
    state = runtime.create_or_load_session()
    marker = "EXACT-SEARCH-MARKER-2048"
    text = ("irrelevant bulk " * 5000) + marker + (" trailing bulk" * 5000)
    view = runtime._completion_evidence_literal_search_view(
        state,
        text=text,
        queries=(marker,),
        context_limit_resolution=(2048, "test"),
    )
    assert view is not None
    assert marker in view["literal_search_excerpt"]
    assert view["literal_search_excerpt_tokens"] <= 512
    assert view["literal_search_matched_queries"] == [marker]
    assert runtime._completion_evidence_literal_search_view(
        state,
        text=text,
        queries=("DOES-NOT-EXIST",),
        context_limit_resolution=(2048, "test"),
    ) is None


def test_completion_receives_current_turn_worker_inventory_without_tool_call(make_config):
    client = _CompletionClient([json.dumps({'complete': True, 'reason': 'Inventory verified', 'remaining_work': []})])
    runtime = AgentRuntime(make_config(model__context_limit=12000), model_client=client)
    state = runtime.create_or_load_session()
    runtime._record_message(state, Message(role='user', content='Report every outstanding question', created_at='t'))
    inventory = runtime.history.record_event(state, 'worker_question_inventory', {
        'complete': True, 'scope': 'all configured workers', 'questions': [
            {'question_id': 'q-one', 'question': 'Which critical deployment target?', 'criticality': 'blocking'},
            {'question_id': 'q-two', 'question': 'Which optional accent color?', 'criticality': 'optional'}],
        'pending_revisions': [], 'workers': []})
    action = AgentAction(assistant_message='Which critical deployment target? Which optional accent color?',
        tool_calls=[], continue_loop=False, silent_completion=False,
        status=AgentStatus('Observed', 'Report', 'Exact inventory supplied', 'normal'), questions=[])
    result = runtime._evaluate_completion(state, original_request='Report every outstanding question',
        selected_action=action, tool_results=[])
    assert result['complete']
    prompt = client.requests[-1]['prompt']
    assert 'q-one' in prompt and 'q-two' in prompt
    assert any(ref['sequence'] == inventory.sequence and ref['hash'] == inventory.hash
               for ref in result['evidence_source_references'])


def test_single_verdict_native_template_preserves_exact_component_accounting(make_config):
    from swaag.utils import sha256_text
    class TrimmingTemplateClient(_CompletionClient):
        def render_chat_prompt(self, messages):
            # The deployed Qwen template trims message edges. Harness-added
            # whitespace must not force us to discard exact user content.
            return {'prompt': ''.join('<'+m['role']+'>'+m['content'].strip()+'</'+m['role']+'>' for m in messages)+'<assistant>',
                    'prompt_protocol_sha256':sha256_text('deployed-trimming-template')}
    runtime = AgentRuntime(make_config(),model_client=TrimmingTemplateClient([]))
    exact = '\n  Keep this precise user wording.  \n'
    assembly = runtime.prompts.build_completion_verdict_prompt(original_request=exact,
        assistant_message='The instruction is retained.',status_json='{}')
    runtime._materialize_prompt_protocol(assembly)
    assert exact in assembly.prompt_text
    assert ''.join(component.text for component in assembly.components) == assembly.prompt_text


def test_core_policy_audit_reference_preserves_exact_recovery_and_integrity(make_config):
    import copy
    import pytest
    from swaag.communication import CommunicationService
    from swaag.evidence_sources import RuntimeAuditEvidenceProvider
    from swaag.history import HistoryInvariantError
    runtime = AgentRuntime(make_config(model__context_limit=32000), model_client=_CompletionClient([]))
    service = CommunicationService(runtime, orchestrator_runtime=runtime)
    try:
        state = service._orchestrator_state()
        event = next(e for e in runtime.history.read_history(state.session_id)
                     if e.event_type == 'prompt_instruction_added')
        original = event.payload['instruction']['content']
        view = runtime._completion_historical_evidence_row(event)
        assert view['evidence_view'] == 'core_policy_audit_reference'
        assert original not in json.dumps(view)
        assert event.payload['instruction']['content'] == original
        provider = RuntimeAuditEvidenceProvider()
        inventory = provider.inventory(config=runtime.config, state=state,
                                       source_events=[event], referenced_values={f'{state.session_id}:{event.sequence}'})
        assert len(inventory) == 1
        exact = provider.reexpand(config=runtime.config, state=state, source=inventory[0])
        assert exact['integrity_verified'] is True
        assert json.loads(exact['text'])['payload']['instruction']['content'] == original
        wrong_hash = {**inventory[0], 'sha256':'wrong'}
        with pytest.raises(HistoryInvariantError, match='differs'):
            provider.reexpand(config=runtime.config, state=state, source=wrong_hash)
        other_session = copy.deepcopy(inventory[0])
        other_session['source_event_references'][0]['session_id'] = 'another-session'
        with pytest.raises(HistoryInvariantError, match='cross'):
            provider.reexpand(config=runtime.config, state=state, source=other_session)
    finally:
        service.close()


def test_completion_can_request_exact_core_policy_audit_text(make_config):
    from swaag.communication import CommunicationService
    from tests.test_agent_action_loop import FakeModelClient
    holder = {}
    def request_source(payload):
        assert holder['content'] not in payload['prompt']
        return json.dumps({'complete':False,'reason':'The user asks for the exact historical policy.',
            'remaining_work':[], 'evidence_requests':[{
                'source_kind':'runtime_audit','source_id':holder['source_id'],
                'purpose':'Check the exact requested historical policy text.','literal_query':''}]})
    def check_source(payload):
        assert holder['content'] in payload['prompt']
        result = {'complete':True,'reason':'The exact source was recovered.','remaining_work':[]}
        if 'evidence_requests' in payload['json_schema']['properties']:
            result['evidence_requests'] = []
        return json.dumps(result)
    runtime = AgentRuntime(make_config(model__context_limit=32000),
                           model_client=FakeModelClient([request_source,check_source]))
    service = CommunicationService(runtime, orchestrator_runtime=runtime)
    try:
        state = service._orchestrator_state()
        event = next(e for e in runtime.history.read_history(state.session_id)
                     if e.event_type == 'prompt_instruction_added')
        holder.update(content=event.payload['instruction']['content'],
                      source_id=f'{state.session_id}:{event.sequence}')
        request = 'Verify the exact historical orchestrator policy text.'
        runtime.history.record_event(state, 'turn_started', {'turn_index':1,'user_text':request})
        result = runtime._evaluate_completion(state, original_request=request,
                       selected_action=_completed_action(), tool_results=[])
        assert result['complete'] is True
        assert len(runtime.client.requests) == 2
        assert runtime.history.read_history(state.session_id)[event.sequence-1].payload['instruction']['content'] == holder['content']
    finally:
        service.close()


def test_telemetry_bundle_preserves_task_rows_and_exact_range_recovery(make_config):
    import pytest
    from dataclasses import asdict
    from swaag.evidence_sources import RuntimeTelemetryEvidenceProvider
    from swaag.history import HistoryInvariantError
    runtime = AgentRuntime(make_config(model__context_limit=32000), model_client=_CompletionClient([]))
    state = runtime.create_or_load_user_session('Keep this exact original requirement.')
    first = runtime.history.record_event(state, 'budget_checked', {
        'kind':'action', 'prompt_mode':'standard', 'cap_error':'',
        'budget_report':{'measurement':'FIRST_TELEMETRY_751', 'tokens':123}})
    canonical = runtime.history.record_event(state, 'message_added', {'message':{
        'role':'user', 'content':'SECOND_USER_AUTHORITY_953: Do not publish.',
        'created_at':first.timestamp, 'metadata':{}}})
    last = runtime.history.record_event(state, 'budget_checked', {
        'kind':'completion_evaluation', 'prompt_mode':'standard', 'cap_error':'',
        'budget_report':{'measurement':'LAST_TELEMETRY_752', 'tokens':456}})
    events = runtime.history.read_history(state.session_id)
    rows = runtime._completion_historical_evidence_rows(events)
    persisted_canonical = next(e for e in events if e.sequence == canonical.sequence)
    assert runtime._communication_evidence_row(persisted_canonical) in rows
    assert 'FIRST_TELEMETRY_751' not in json.dumps(rows)
    inventory = runtime._completion_evidence_source_inventory(state, evidence_rows=[], historical_events=events)
    source = next(x for x in inventory if x['source_kind'] == 'runtime_telemetry')
    assert source['event_count'] == 2
    assert source['first_sequence'] == first.sequence and source['last_sequence'] == last.sequence
    provider = RuntimeTelemetryEvidenceProvider()
    recovered = provider.reexpand(config=runtime.config, state=state, source=source)
    assert json.loads(recovered['text']) == [asdict(first), asdict(last)]
    assert recovered['integrity_verified'] is True
    with pytest.raises(HistoryInvariantError, match='differs'):
        provider.reexpand(config=runtime.config, state=state, source={**source, 'sha256':'wrong'})
    with pytest.raises(HistoryInvariantError, match='cross'):
        provider.reexpand(config=runtime.config, state=state, source={**source, 'session_id':'other'})
    with pytest.raises(HistoryInvariantError, match='differs'):
        provider.reexpand(config=runtime.config, state=state, source={**source, 'last_sequence':last.sequence+1})
    assert runtime.history.read_history(state.session_id) == events


def test_completion_can_recover_requested_runtime_measurements(make_config):
    from tests.test_agent_action_loop import FakeModelClient
    holder = {}
    def request_source(payload):
        assert 'MEASURED_TOKEN_COUNT_626' not in payload['prompt']
        assert 'runtime_telemetry' in payload['prompt']
        return json.dumps({'complete':False, 'reason':'Need the requested exact measurements.',
            'remaining_work':[], 'evidence_requests':[{'source_kind':'runtime_telemetry',
            'source_id':holder['source_id'], 'purpose':'Inspect the exact historical measurement.',
            'literal_query':''}]})
    def verify(payload):
        assert 'MEASURED_TOKEN_COUNT_626' in payload['prompt']
        result = {'complete':True, 'reason':'The exact measurements are available.', 'remaining_work':[]}
        if 'evidence_requests' in payload['json_schema']['properties']:
            result['evidence_requests'] = []
        return json.dumps(result)
    runtime = AgentRuntime(make_config(model__context_limit=32000), model_client=FakeModelClient([request_source, verify]))
    state = runtime.create_or_load_user_session('Inspect the exact prior token measurements.')
    event = runtime.history.record_event(state, 'budget_checked', {'kind':'action',
        'prompt_mode':'standard', 'cap_error':'', 'budget_report':{'measurement':'MEASURED_TOKEN_COUNT_626'}})
    holder['source_id'] = f'{state.session_id}:{event.sequence}-{event.sequence}'
    request = 'Inspect the exact prior token measurements.'
    runtime.history.record_event(state, 'turn_started', {'turn_index':1, 'user_text':request})
    result = runtime._evaluate_completion(state, original_request=request,
        selected_action=_completed_action(), tool_results=[])
    assert result['complete'] is True
    assert len(runtime.client.requests) == 2


def test_both_completion_modes_preserve_task_lifecycle_and_scope(make_config):
    builder = PromptBuilder(make_config())
    for build in (builder.build_completion_evaluation_prompt, builder.build_completion_verdict_prompt):
        assembly = build(original_request='Hold the release until I explicitly approve it.',
                         assistant_message='Checks passed; release awaits approval.', status_json='{}')
        lifecycle = [c for c in assembly.components if c.name == 'completion_lifecycle']
        assert len(lifecycle) == 1
        assert lifecycle[0].category == 'instruction'
        assert lifecycle[0].text in assembly.prompt_text
        assert 'input_required' in lifecycle[0].text
        assert 'cancellation' in lifecycle[0].text
        assert 'foreground status answer' in lifecycle[0].text
        assert 'Hold the release until I explicitly approve it.' in assembly.prompt_text
        assert ''.join(c.text for c in assembly.components) == assembly.prompt_text


def test_context_preparation_audit_is_recoverable_without_replaying_it_as_task_evidence(make_config):
    from dataclasses import asdict
    from swaag.evidence_sources import RuntimeTelemetryEvidenceProvider, runtime_telemetry_reference
    runtime = AgentRuntime(make_config(model__context_limit=32000), model_client=_CompletionClient([]))
    state = runtime.create_or_load_user_session('Do not publish until I approve.')
    first = runtime.history.record_event(state, 'budget_checked', {
        'kind':'action', 'prompt_mode':'standard', 'cap_error':'', 'budget_report':{'tokens':123}})
    payloads = {
        'selection_output_counted': {'text_sha256':'a'*64, 'text_chars':20, 'tokens':7,
            'exact':True, 'strategy':'provider'},
        'semantic_reduction_output_exhausted': {'kind':'history_verbatim_selection',
            'hierarchical_depth':2, 'input_tokens':100, 'reserved_response_tokens':32,
            'finish_reason':'length'},
        'tool_result_projected': {'source_event_sequence':first.sequence,
            'source_event_hash':first.hash, 'tool_name':'runtime_snapshot_lookup',
            'target_tokens':64, 'original_tokens':1000, 'projected_tokens':50,
            'overflow_tokens':200, 'projection':'DERIVED_CONTEXT_VIEW_819'},
        'tool_result_projection_reused': {'source_event_sequence':first.sequence,
            'source_event_hash':first.hash, 'projection_event_sequence':first.sequence,
            'target_tokens':64, 'projected_tokens':50},
    }
    audits = [runtime.history.record_event(state, kind, payload) for kind,payload in payloads.items()]
    user = runtime.history.record_event(state, 'message_added', {'message':{
        'role':'user', 'content':'Do not publish until I approve.',
        'created_at':first.timestamp, 'metadata':{}}})
    effect = runtime.history.record_event(state, 'tool_result', {
        'tool_name':'shell', 'raw_input':{}, 'validated_input':{},
        'output':{'receipt':'EXACT_EFFECT_RECEIPT_820'}, 'success':True})
    last = runtime.history.record_event(state, 'budget_checked', {
        'kind':'action', 'prompt_mode':'standard', 'cap_error':'', 'budget_report':{'tokens':456}})
    events = runtime.history.read_history(state.session_id)
    rows = runtime._completion_historical_evidence_rows(events)
    assert 'DERIVED_CONTEXT_VIEW_819' not in json.dumps(rows)
    assert 'Do not publish until I approve.' in json.dumps(rows)
    assert 'EXACT_EFFECT_RECEIPT_820' in json.dumps(rows)
    assert all(any(row.get('sequence') == event.sequence for row in rows) for event in (user,effect))
    inventory = runtime._completion_evidence_source_inventory(state, evidence_rows=[], historical_events=events)
    source = next(x for x in inventory if x['source_kind'] == 'runtime_telemetry')
    provider = RuntimeTelemetryEvidenceProvider()
    recovered = provider.reexpand(config=runtime.config, state=state, source=source)
    assert json.loads(recovered['text']) == [asdict(e) for e in [first,*audits,last]]
    # Old references freeze their event types and must not silently absorb new audits.
    old_source = runtime_telemetry_reference([first,last])
    old = provider.reexpand(config=runtime.config, state=state, source=old_source)
    assert json.loads(old['text']) == [asdict(first),asdict(last)]
    assert runtime.history.read_history(state.session_id) == events
