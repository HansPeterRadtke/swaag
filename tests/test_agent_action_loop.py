from __future__ import annotations

import json

import pytest
from typing import Any, Callable

from swaag.model import CompletionRequestPolicy
from swaag.runtime import AgentRuntime, RunCancellationRequested
from swaag.types import Message
from swaag.utils import stable_json_dumps
from swaag.grammar import agent_action_contract
from swaag.types import CompletionResult, ContractSpec


class FakeModelClient:
    is_deterministic_test_client = True

    def __init__(self, responses: list[str | Callable[[dict[str, Any]], str]]):
        self.responses = list(responses)
        self.requests: list[dict[str, Any]] = []

    def health(self) -> dict[str, Any]:
        return {"status": "ok"}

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
        return CompletionRequestPolicy(
            profile_name="test",
            structured_output_mode="server_schema",
            effective_contract_mode=contract.mode,
            effective_timeout_seconds=30,
            progress_poll_seconds=0.01,
        )

    def resolve_contract(
        self,
        contract: ContractSpec,
        *,
        kind: str,
        prompt: str,
        max_tokens: int,
        live_mode: bool = False,
    ) -> tuple[ContractSpec, CompletionRequestPolicy]:
        return contract, self.select_request_policy(
            contract=contract, kind=kind, prompt=prompt, max_tokens=max_tokens, live_mode=live_mode
        )

    def build_completion_request(
        self,
        prompt: str,
        *,
        max_tokens: int,
        contract: ContractSpec,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        return {
            "prompt": prompt,
            "n_predict": max_tokens,
            "temperature": 0.0 if temperature is None else temperature,
            "contract": contract.name,
            "json_schema": contract.json_schema,
        }

    def send_completion(
        self,
        payload: dict[str, Any],
        *,
        timeout_seconds: int | None = None,
        progress_callback=None,
    ) -> CompletionResult:
        self.requests.append(payload)
        if not self.responses:
            raise AssertionError("No fake model responses left")
        response = self.responses.pop(0)
        if callable(response):
            response = response(payload)
        return CompletionResult(
            text=response,
            raw_request=payload,
            raw_response={"content": response},
            prompt_tokens=None,
            completion_tokens=None,
            finish_reason="stop",
        )


class OutputLimitedFakeModelClient(FakeModelClient):
    def __init__(self, responses, *, limit_contract: str | None = None):
        super().__init__(responses)
        self.limit_contract = limit_contract
        self.was_limited = False

    def send_completion(
        self,
        payload: dict[str, Any],
        *,
        timeout_seconds: int | None = None,
        progress_callback=None,
    ) -> CompletionResult:
        should_limit = (
            not self.was_limited
            and (self.limit_contract is None or payload.get("contract") == self.limit_contract)
        )
        if should_limit:
            self.was_limited = True
            self.requests.append(payload)
            return CompletionResult(
                text="{",
                raw_request=payload,
                raw_response={"content": "{", "stop_type": "limit"},
                prompt_tokens=None,
                completion_tokens=payload["n_predict"],
                finish_reason="length",
            )
        return super().send_completion(
            payload,
            timeout_seconds=timeout_seconds,
            progress_callback=progress_callback,
        )


class CharacterCountSummaryClient(FakeModelClient):
    def __init__(self, marker: str):
        super().__init__([])
        self.marker = marker

    def tokenize(self, text: str) -> int:
        return len(text)

    def send_completion(
        self,
        payload: dict[str, Any],
        *,
        timeout_seconds: int | None = None,
        progress_callback=None,
    ) -> CompletionResult:
        del timeout_seconds, progress_callback
        self.requests.append(payload)
        if payload.get("contract") == "history_compaction_selection":
            prompt = str(payload.get("prompt", ""))
            projection = self.marker if self.marker in prompt else ""
            response = json.dumps(
                {
                    "criticality": "compressible",
                    "reason_code": "redundant_progress",
                    "projection": projection,
                }
            )
        elif payload.get("contract") == "history_verbatim_selection":
            selected = [
                line.split()[0]
                for line in str(payload.get("prompt", "")).splitlines()
                if line.startswith("M") and self.marker in line
            ]
            response = json.dumps(
                {"selected_line_ids": selected, "reason": "preserve exact marker fragments"}
            )
        elif payload.get("contract") == "summary":
            summary = self.marker if self.marker in str(payload["prompt"]) else "fragment retained"
            response = json.dumps(
                {"summary": summary, "preserve_recent_messages": 0, "verbatim_spans": []}
            )
        else:
            assert payload.get("contract") == "evidence_projection"
            projection = self.marker if self.marker in str(payload["prompt"]) else "fragment retained"
            response = json.dumps({"projection": projection})
        return CompletionResult(
            text=response,
            raw_request=payload,
            raw_response={"content": response},
            prompt_tokens=None,
            completion_tokens=None,
            finish_reason="stop",
        )


def _action(
    *,
    message: str = "",
    tool_calls: list[tuple[str, dict[str, Any]]] | None = None,
    continue_loop: bool = False,
    just_happened: str = "The current request was received or the previous step completed.",
    situation: str = "Working on the current request.",
    status_action: str = "Choose and execute the next useful action.",
    reason: str = "This advances the user's request using current evidence.",
    importance: str = "normal",
    silent_completion: bool = False,
) -> str:
    return json.dumps(
        {
            "assistant_message": message,
            "tool_calls": [
                {"tool_name": name, "arguments": arguments}
                for name, arguments in (tool_calls or [])
            ],
            "continue_loop": continue_loop,
            "silent_completion": silent_completion,
            "status": {
                "just_happened": just_happened,
                "situation": situation,
                "action": status_action,
                "reason": reason,
                "importance": importance,
            },
        }
    )


def _runtime(make_config, responses: list[str | Callable[[dict[str, Any]], str]]) -> tuple[AgentRuntime, FakeModelClient]:
    client = FakeModelClient(responses)
    runtime = AgentRuntime(make_config(model__context_limit=32_000), model_client=client)
    return runtime, client


def test_direct_answer_is_one_constrained_model_call_with_all_tools(make_config) -> None:
    request = "What model are you?"
    runtime, client = _runtime(
        make_config,
        [_action(message="I am the configured SWAAG model.")],
    )

    result = runtime.run_turn(request)

    assert result.assistant_text == "I am the configured SWAAG model."
    assert [item["contract"] for item in client.requests] == ["agent_action"]
    prompt = str(client.requests[0]["prompt"])
    assert request in prompt
    for tool_name in runtime.tools.tool_names(runtime.config):
        assert f"- name: {tool_name}\n" in prompt
    schema = client.requests[0]["json_schema"]
    assert set(schema["properties"]) == {"assistant_message", "tool_calls", "continue_loop", "silent_completion", "status", "questions", "response_constraints"}
    events = runtime.history.read_history(result.session_id)
    assert not any(event.event_type in {"plan_created", "plan_updated"} for event in events)
    assert not any(event.event_type.startswith("plan_") for event in events)
    sent = next(event for event in events if event.event_type == "model_request_sent")
    provenance = sent.payload["context_provenance"]
    context_reference = provenance["context_compiled"]
    prompt_reference = provenance["prompt_built"]
    by_sequence = {event.sequence: event for event in events}
    assert by_sequence[context_reference["sequence"]].hash == context_reference["event_hash"]
    assert by_sequence[prompt_reference["sequence"]].hash == prompt_reference["event_hash"]
    assert provenance["input_tokens"] == sent.payload["budget_report"]["input_tokens"]
    assert {item["category"] for item in provenance["components"]} >= {
        "instruction",
        "current_user",
        "constraint_schema",
    }


def test_blocking_question_disclosure_is_repaired_without_retry(make_config) -> None:
    config = make_config(model__context_limit=32_000, tools__staged_discovery=False)
    config.tools.enabled = []
    payload = json.loads(_action(message="I need you to choose one target.", continue_loop=False))
    payload["questions"] = [{
        "question": "Which target should I use: alpha or beta?",
        "criticality": "blocking",
        "importance": "critical",
        "reason": "The destructive target is ambiguous.",
        "assumption_if_unanswered": "",
    }]
    client = FakeModelClient([json.dumps(payload)])
    runtime = AgentRuntime(config, model_client=client)

    result = runtime.run_turn("Delete the intended target, but do not guess.")

    assert len(client.requests) == 1
    assert "Which target should I use: alpha or beta?" in result.assistant_text
    events = runtime.history.read_history(result.session_id)
    assert not any(event.event_type == "agent_action_rejected" for event in events)
    question = next(event for event in events if event.event_type == "agent_question")
    assert question.payload["question"] == "Which target should I use: alpha or beta?"


def test_optional_question_disclosure_appends_exact_assumption(make_config) -> None:
    config = make_config(model__context_limit=32_000, tools__staged_discovery=False)
    config.tools.enabled = ["calculator"]
    payload = json.loads(_action(
        message="I can continue while you decide.",
        tool_calls=[("calculator", {"expression": "6 * 7"})],
        continue_loop=True,
    ))
    payload["questions"] = [{
        "question": "Do you prefer decimal or hexadecimal output?",
        "criticality": "optional",
        "importance": "normal",
        "reason": "Presentation preference does not block the calculation.",
        "assumption_if_unanswered": "Use decimal output.",
    }]
    client = FakeModelClient([json.dumps(payload), _action(message="42")])
    runtime = AgentRuntime(config, model_client=client)

    result = runtime.run_turn("Calculate 6 * 7; format is not critical.")

    assert len(client.requests) == 2
    first_action = next(event for event in runtime.history.read_history(result.session_id) if event.event_type == "agent_action_selected")
    assert "Do you prefer decimal or hexadecimal output?" in first_action.payload["action"]["assistant_message"]
    assert "Use decimal output." in first_action.payload["action"]["assistant_message"]
    assert not any(event.event_type == "agent_action_rejected" for event in runtime.history.read_history(result.session_id))


def test_nonterminal_nonpositive_word_count_is_normalized_without_retry(make_config) -> None:
    config = make_config(model__context_limit=32_000, tools__staged_discovery=False)
    config.tools.enabled = ["calculator"]
    first = json.loads(
        _action(
            tool_calls=[("calculator", {"expression": "6 * 7"})],
            continue_loop=True,
        )
    )
    first["response_constraints"] = {"exact_word_count": 0}
    client = FakeModelClient([json.dumps(first), _action(message="42")])
    runtime = AgentRuntime(config, model_client=client)

    result = runtime.run_turn("Calculate 6 * 7 with the calculator.")

    assert result.assistant_text == "42"
    assert [item.tool_name for item in result.tool_results] == ["calculator"]
    assert len(client.requests) == 2
    events = runtime.history.read_history(result.session_id)
    assert not any(event.event_type == "agent_action_rejected" for event in events)


@pytest.mark.parametrize("invalid_count", [0, -1])
def test_terminal_nonpositive_word_count_is_normalized_without_retry(make_config, invalid_count) -> None:
    config = make_config(model__context_limit=32_000, tools__staged_discovery=False)
    config.tools.enabled = []
    payload = json.loads(_action(message="done", continue_loop=False))
    payload["response_constraints"] = {"exact_word_count": invalid_count}
    client = FakeModelClient([json.dumps(payload)])
    runtime = AgentRuntime(config, model_client=client)

    result = runtime.run_turn("Reply done.")

    assert result.assistant_text == "done"
    assert len(client.requests) == 1
    events = runtime.history.read_history(result.session_id)
    assert not any(event.event_type == "agent_action_rejected" for event in events)

def test_current_user_request_preserves_leading_and_trailing_whitespace_verbatim(make_config) -> None:
    request = "\n  exact outer whitespace matters  \n"
    runtime, client = _runtime(make_config, [_action(message="done")])

    result = runtime.run_turn(request)

    prompt = str(client.requests[0]["prompt"])
    assert "Original user request, verbatim and authoritative:\n" + request in prompt
    assert "Current user message, verbatim:\n" + request in prompt
    events = runtime.history.read_history(result.session_id)
    started = next(event for event in events if event.event_type == "turn_started")
    assert started.payload["user_text"] == request
    rebuilt = runtime.history.rebuild_from_history(result.session_id)
    user_messages = [message.content for message in rebuilt.messages if message.role == "user"]
    assert user_messages[-1] == request


def test_terminal_assistant_text_preserves_outer_whitespace_verbatim(make_config) -> None:
    exact = "\n  exact assistant formatting  \n"
    runtime, _client = _runtime(make_config, [_action(message=exact)])

    result = runtime.run_turn("Return the requested exact format.")

    assert result.assistant_text == exact
    state = runtime.history.rebuild_from_history(result.session_id)
    assert state.messages[-1].role == "assistant"
    assert state.messages[-1].content == exact
    finished = [
        event for event in runtime.history.read_history(result.session_id)
        if event.event_type == "turn_finished"
    ][-1]
    assert finished.payload["assistant_text"] == exact


def test_pending_control_replay_preserves_outer_whitespace_verbatim(make_config) -> None:
    control = "\n  preserve this redirected instruction exactly  \n"
    observed: dict[str, str] = {}

    def finish(payload: dict[str, Any]) -> str:
        observed["prompt"] = str(payload["prompt"])
        return _action(message="done")

    runtime, _client = _runtime(make_config, [finish])
    state = runtime.create_or_load_session()
    runtime.history.enqueue_control_message(state.session_id, control, source="test")

    runtime.run_turn_in_session(state, "Continue the task.")

    assert control in observed["prompt"]
    processed = [
        event.payload["message"]
        for event in runtime.history.read_history(state.session_id)
        if event.event_type == "control_message_processed"
    ]
    assert processed == [control]


def test_request_provenance_is_not_limited_to_a_fixed_recent_window(make_config) -> None:
    runtime, _client = _runtime(make_config, [_action(message="done")])
    record_prompt_built = runtime._record_prompt_built

    def record_prompt_with_intervening_events(state, assembly, contract, report):
        record_prompt_built(state, assembly, contract, report)
        for action_index in range(80):
            runtime.history.record_event(
                state,
                "assistant_progress",
                {
                    "action_index": action_index,
                    "assistant_text": "durable progress",
                },
            )

    runtime._record_prompt_built = record_prompt_with_intervening_events

    result = runtime.run_turn("Return a concise answer.")
    sent = next(
        event
        for event in runtime.history.read_history(result.session_id)
        if event.event_type == "model_request_sent"
    )

    assert sent.payload["context_provenance"]["context_compiled"] is not None
    assert sent.payload["context_provenance"]["prompt_built"] is not None


def test_output_limit_rebuilds_action_with_more_headroom(make_config) -> None:
    config = make_config(model__context_limit=12_000)
    client = OutputLimitedFakeModelClient([_action(message="done")])
    runtime = AgentRuntime(config, model_client=client)

    result = runtime.run_turn("Return a concise answer.")

    assert result.assistant_text == "done"
    assert len(client.requests) == 2
    assert client.requests[1]["n_predict"] > client.requests[0]["n_predict"]
    # Truncation changes capacity, not task authority or the history-reuse key.
    assert client.requests[1]["prompt"] == client.requests[0]["prompt"]
    events = runtime.history.read_history(result.session_id)
    exhausted = [event for event in events if event.event_type == "model_output_budget_exhausted"]
    assert len(exhausted) == 1


@pytest.mark.parametrize("projection_objective", [None, "same-task-fingerprint"])
def test_history_compaction_creates_replayable_summary_with_exact_sources(
    make_config, projection_objective,
) -> None:
    config = make_config(model__context_limit=32_000)
    def compaction_response(payload: dict[str, Any]) -> str:
        if payload["contract"] == "history_compaction_selection":
            return json.dumps({"criticality": "compressible", "reason_code": "redundant_progress", "projection": ""})
        if payload["contract"] == "history_verbatim_selection":
            return json.dumps({"selected_line_ids": [], "reason": "synthetic summary path"})
        assert payload["contract"] == "summary"
        return json.dumps({"summary": 'Earlier facts summarized.', "preserve_recent_messages": 0, "verbatim_spans": []})

    client = FakeModelClient([compaction_response for _ in range(256)])
    runtime = AgentRuntime(config, model_client=client)
    state = runtime.create_or_load_session()
    for role, content in (
        ("user", "first " * 200),
        ("assistant", "second"),
        ("user", "third"),
        ("assistant", "fourth"),
    ):
        runtime._record_message(state, Message(role=role, content=content, created_at="t"))

    assert runtime._compact_once(state, projection_objective_sha256=projection_objective) is True

    assert state.messages[0].role == "summary"
    assert state.messages[0].metadata.get("projection_objective_sha256") == projection_objective
    assert state.messages[0].metadata["source_event_references"]
    assert state.messages[0].metadata["projection_event_sequence"] > 0
    compressed = next(
        event
        for event in runtime.history.read_history(state.session_id)
        if event.event_type == "history_compressed"
    )
    assert compressed.payload["source_message_start"] == 0
    assert compressed.payload["candidate_source_message_count"] == compressed.payload["source_message_count"]
    assert 1 <= compressed.payload["source_message_count"] < 4
    assert compressed.payload["actual_recovered_tokens"] > 0
    assert compressed.payload["required_recovery_tokens"] == 1
    rebuilt = runtime.history.rebuild_from_history(state.session_id, prefer_checkpoint=False)
    assert rebuilt.messages == state.messages


def test_history_compaction_skips_output_exhausted_candidate_without_mutating_history(
    make_config,
) -> None:
    class _AlwaysLimitedSummaryClient(FakeModelClient):
        def send_completion(
            self,
            payload: dict[str, Any],
            *,
            timeout_seconds: int | None = None,
            progress_callback=None,
        ) -> CompletionResult:
            if payload["contract"] == "summary":
                self.requests.append(payload)
                return CompletionResult(
                    text="{",
                    raw_request=payload,
                    raw_response={"content": "{", "stop_type": "limit"},
                    prompt_tokens=None,
                    completion_tokens=payload["n_predict"],
                    finish_reason="length",
                )
            return super().send_completion(
                payload,
                timeout_seconds=timeout_seconds,
                progress_callback=progress_callback,
            )

    def selector(payload: dict[str, Any]) -> str:
        assert payload["contract"] == "history_compaction_selection"
        return json.dumps(
            {"criticality": "ordinary", "reason_code": "current_direction", "projection": ""}
        )

    client = _AlwaysLimitedSummaryClient([selector for _ in range(256)])
    runtime = AgentRuntime(
        make_config(model__context_limit=32_000, model__max_retries=1),
        model_client=client,
    )
    state = runtime.create_or_load_session()
    for role, content in (
        ("user", "routine alpha " * 500),
        ("assistant", "routine beta " * 500),
        ("user", "routine gamma " * 500),
        ("assistant", "routine delta " * 500),
    ):
        runtime._record_message(
            state, Message(role=role, content=content, created_at="t")
        )
    before = [(m.role, m.content) for m in state.messages]

    assert runtime._compact_once(state) is False
    assert [(m.role, m.content) for m in state.messages] == before
    exhaustion_events = [
        event
        for event in runtime.history.read_history(state.session_id)
        if event.event_type == "model_output_budget_exhausted"
    ]
    assert exhaustion_events
    assert not any(
        event.event_type == "history_compressed"
        for event in runtime.history.read_history(state.session_id)
    )



def test_history_compaction_skips_summary_with_invented_verbatim_span_without_mutating_history(
    make_config,
) -> None:
    calls = {"summary": 0}

    def response(payload: dict[str, Any]) -> str:
        if payload["contract"] == "history_compaction_selection":
            return json.dumps(
                {"criticality": "ordinary", "reason_code": "current_direction", "projection": ""}
            )
        if payload["contract"] == "history_verbatim_selection":
            return json.dumps({"selected_line_ids": [], "reason": "none"})
        assert payload["contract"] == "summary"
        calls["summary"] += 1
        return json.dumps(
            {
                "summary": "Model-derived summary.",
                "preserve_recent_messages": 0,
                "verbatim_spans": ["invented exact quote that is absent"],
            }
        )

    client = FakeModelClient([response for _ in range(256)])
    runtime = AgentRuntime(make_config(model__context_limit=32_000), model_client=client)
    state = runtime.create_or_load_session()
    for role, content in (
        ("user", "alpha " * 500),
        ("assistant", "beta " * 500),
        ("user", "gamma " * 500),
        ("assistant", "delta " * 500),
    ):
        runtime._record_message(state, Message(role=role, content=content, created_at="t"))
    before = [(m.role, m.content) for m in state.messages]

    assert runtime._compact_once(state) is False
    assert calls["summary"] > 1
    assert [(m.role, m.content) for m in state.messages] == before
    assert not any(
        event.event_type == "history_compressed"
        for event in runtime.history.read_history(state.session_id)
    )


def test_summary_structured_output_reserve_accounts_for_exact_spans() -> None:
    assert AgentRuntime._summary_structured_output_reserve(
        target_summary_tokens=230, source_tokens=500
    ) == 818
    assert AgentRuntime._summary_structured_output_reserve(
        target_summary_tokens=100, source_tokens=50
    ) == 278
    assert AgentRuntime._summary_structured_output_reserve(
        target_summary_tokens=100, source_tokens=10_000
    ) == 484


@pytest.mark.parametrize("selector_level", ["ordinary", "important", "compressible"])
def test_history_compaction_refines_semantic_summary_with_frozen_exact_spans(
    make_config, selector_level,
) -> None:
    direct_projection = selector_level == "compressible"
    marker = "exact-preserved-marker-991"

    def response(payload: dict[str, Any]) -> str:
        contract = payload["contract"]
        if contract == "history_compaction_selection":
            return json.dumps(
                {"criticality": selector_level,
                 "reason_code": "redundant_progress" if direct_projection else "current_direction",
                 "projection": "verbose " * 3_000 if direct_projection else ""}
            )
        if contract == "history_verbatim_selection":
            selected = [
                line.split()[0] for line in str(payload["prompt"]).splitlines()
                if line.startswith("M") and marker in line
            ]
            return json.dumps({"selected_line_ids": selected, "reason": "exact fact"})
        if contract == "summary":
            return json.dumps(
                {
                    "summary": "verbose " * 3_000,
                    "preserve_recent_messages": 0,
                    "verbatim_spans": [marker],
                }
            )
        assert contract == "summary_refinement"
        assert marker in str(payload["prompt"])
        assert "Frozen verbatim spans" in str(payload["prompt"])
        return json.dumps({"summary": "Compact relationship retained."})

    client = FakeModelClient([response for _ in range(256)])
    runtime = AgentRuntime(
        make_config(model__context_limit=32_000), model_client=client
    )
    state = runtime.create_or_load_session()
    for role, content in (
        ("user", ("routine source material " * 500) + marker),
        ("assistant", "acknowledged"),
        ("user", "continue"),
        ("assistant", "continuing"),
    ):
        runtime._record_message(
            state, Message(role=role, content=content, created_at="t")
        )

    assert runtime._compact_once(state) is True

    contracts = [request["contract"] for request in client.requests]
    assert ("summary" in contracts) is (not direct_projection)
    assert "summary_refinement" in contracts
    refinement = next(
        request for request in client.requests if request["contract"] == "summary_refinement"
    )
    assert set(refinement["json_schema"]["required"]) == {"summary"}
    assert "verbatim_spans" not in refinement["json_schema"]["properties"]
    assert "preserve_recent_messages" not in refinement["json_schema"]["properties"]
    assert marker in state.messages[0].content
    assert "Compact relationship retained." in state.messages[0].content
    compressed = next(
        event
        for event in runtime.history.read_history(state.session_id)
        if event.event_type == "history_compressed"
    )
    assert compressed.payload["actual_recovered_tokens"] > 0
    assert compressed.payload["summary_refinement_used"] is True


def test_action_reexpands_authoritative_history_when_exact_messages_fit(
    make_config,
) -> None:
    marker = "authoritative-history-marker-413"
    def compaction_response(payload: dict[str, Any]) -> str:
        if payload["contract"] == "history_compaction_selection":
            return json.dumps({"criticality": "compressible", "reason_code": "redundant_progress", "projection": ""})
        if payload["contract"] == "history_verbatim_selection":
            return json.dumps({"selected_line_ids": [], "reason": "synthetic summary path"})
        assert payload["contract"] == "summary"
        return json.dumps({"summary": 'Derived summary only.', "preserve_recent_messages": 0, "verbatim_spans": []})

    client = FakeModelClient([compaction_response for _ in range(256)])
    runtime = AgentRuntime(
        make_config(model__context_limit=32_000),
        model_client=client,
    )
    state = runtime.create_or_load_session()
    for role, content in (
        ("user", f"Exact earlier fact: {marker}. " + ("supporting detail " * 300)),
        ("assistant", "I observed the earlier fact."),
        ("user", "Continue using the complete source history."),
        ("assistant", "Continuing."),
    ):
        runtime._record_message(
            state,
            Message(role=role, content=content, created_at="t"),
        )

    assert runtime._compact_once(state) is True
    assert marker not in "\n".join(message.content for message in state.messages)
    authoritative = runtime.history.read_authoritative_messages(state.session_id)
    assert marker in "\n".join(message.content for message in authoritative)

    prepared = runtime._prepare_action_call(
        state,
        original_request="Continue using the complete source history.",
        pending_messages=[],
        tool_specs=[],
        capability_index=[],
        contract=agent_action_contract([]),
        validation_feedback="",
    )

    assert marker in prepared.assembly.prompt_text
    action_compilations = [
        event
        for event in runtime.history.read_history(state.session_id)
        if event.event_type == "context_compiled"
        and event.payload.get("kind") == "action"
    ]
    assert action_compilations[-1].payload["history_source"] == (
        "authoritative_message_events"
    )
    assert action_compilations[-1].payload["candidate_only"] is False


def test_action_uses_derived_history_only_after_measured_raw_overflow(
    make_config,
) -> None:
    marker = "oversized-authoritative-marker-739"
    selector_calls = 0

    def context_reduction_response(payload: dict[str, Any]) -> str:
        nonlocal selector_calls
        if payload["contract"] == "history_verbatim_selection":
            return json.dumps({"selected_line_ids": [], "reason": "synthetic direct projection"})
        assert payload["contract"] == "history_compaction_selection"
        selector_calls += 1
        return json.dumps(
            {
                "criticality": "compressible",
                "reason_code": "redundant_progress",
                "projection": (
                    "Compact derived view."
                    if selector_calls == 1
                    else "Fresh projection for this action."
                ),
            }
        )

    client = FakeModelClient([context_reduction_response for _ in range(256)])
    config = make_config(model__context_limit=32_000)
    runtime = AgentRuntime(config, model_client=client)
    state = runtime.create_or_load_session()
    for role, content in (
        ("user", ("large exact source " * 4_000) + marker),
        ("assistant", "Earlier evidence acknowledged."),
        ("user", "Continue from the available evidence."),
        ("assistant", "Continuing."),
    ):
        runtime._record_message(
            state,
            Message(role=role, content=content, created_at="t"),
        )

    assert runtime._compact_once(state) is True
    config.model.context_limit = 2_000
    prepared = runtime._prepare_action_call(
        state,
        original_request="Continue from the available evidence.",
        pending_messages=[],
        tool_specs=[],
        capability_index=[],
        contract=agent_action_contract([]),
        validation_feedback="",
    )

    assert marker not in prepared.assembly.prompt_text
    assert "Fresh projection for this action." in prepared.assembly.prompt_text
    assert "Compact derived view." not in prepared.assembly.prompt_text
    action_compilations = [
        event
        for event in runtime.history.read_history(state.session_id)
        if event.event_type == "context_compiled"
        and event.payload.get("kind") == "action"
    ]
    assert action_compilations[-2].payload["history_source"] == (
        "authoritative_message_events"
    )
    assert action_compilations[-2].payload["candidate_only"] is True
    assert action_compilations[-2].payload["accounting"]["overflow_tokens"] > 0
    assert action_compilations[-1].payload["history_source"] == (
        "dynamic_history_projection"
    )
    assert action_compilations[-1].payload["candidate_only"] is False
    reprojected = [
        event
        for event in runtime.history.read_history(state.session_id)
        if event.event_type == "history_reprojected"
    ]
    assert len(reprojected) == 1
    assert reprojected[0].payload["projection_source"] == (
        "authoritative_message_events"
    )
    assert reprojected[0].payload["required_recovery_tokens"] == (
        action_compilations[-2].payload["accounting"]["overflow_tokens"]
    )
    rebuilt = runtime.history.rebuild_from_history(
        state.session_id,
        prefer_checkpoint=False,
    )
    assert rebuilt.messages == state.messages


def test_history_summary_recompiles_after_output_starvation(make_config) -> None:
    config = make_config(
        model__context_limit=32_000,
        model__max_retries=1,
    )
    def compaction_response(payload: dict[str, Any]) -> str:
        if payload["contract"] == "history_compaction_selection":
            return json.dumps(
                {
                    "criticality": "ordinary",
                    "reason_code": "current_direction",
                    "projection": "",
                }
            )
        if payload["contract"] == "history_verbatim_selection":
            return json.dumps({"selected_line_ids": [], "reason": "synthetic summary starvation path"})
        assert payload["contract"] == "summary"
        return json.dumps({"summary": 'Earlier facts retained.', "preserve_recent_messages": 0, "verbatim_spans": []})

    client = OutputLimitedFakeModelClient(
        [compaction_response for _ in range(256)],
        limit_contract="summary",
    )
    runtime = AgentRuntime(config, model_client=client)
    state = runtime.create_or_load_session()
    for role, content in (
        ("user", "first fact " * 200),
        ("assistant", "second fact"),
        ("user", "third fact"),
        ("assistant", "fourth fact"),
    ):
        runtime._record_message(
            state,
            Message(role=role, content=content, created_at="t"),
        )

    assert runtime._compact_once(state) is True
    summary_requests = [
        request for request in client.requests if request["contract"] == "summary"
    ]
    assert len(summary_requests) == 2
    assert summary_requests[1]["n_predict"] > summary_requests[0]["n_predict"]
    assert state.messages[0].content == "Earlier facts retained."


def test_history_compaction_target_recovers_only_the_measured_deficit(
    make_config,
) -> None:
    runtime = AgentRuntime(
        make_config(model__context_limit=32_000),
        model_client=FakeModelClient([]),
    )
    state = runtime.create_or_load_session()
    runtime._record_message(
        state,
        Message(role="user", content="durable evidence " * 400, created_at="t"),
    )
    source = state.messages[:1]

    small = runtime._history_compaction_target(
        state,
        source,
        required_recovery_tokens=50,
    )
    large = runtime._history_compaction_target(
        state,
        source,
        required_recovery_tokens=250,
    )

    assert small is not None and large is not None
    assert small[1] == large[1]
    assert small[0] - large[0] == 200


def test_oversized_single_history_message_is_hierarchically_summarized(
    make_config,
) -> None:
    marker = "critical-history-marker-731"
    config = make_config(
        model__context_limit=5_000,
        context__max_compaction_rounds=4,
        context__safety_margin_tokens=32,
    )
    client = CharacterCountSummaryClient(marker)
    runtime = AgentRuntime(config, model_client=client)
    state = runtime.create_or_load_session()
    for role, content in (
        ("user", "A" * 4_000 + marker),
        ("assistant", "second"),
        ("user", "third"),
        ("assistant", "fourth"),
    ):
        runtime._record_message(
            state,
            Message(role=role, content=content, created_at="t"),
        )
    raw_source = next(
        event
        for event in runtime.history.read_history(state.session_id)
        if event.event_type == "message_added" and marker in str(event.payload)
    )

    assert runtime._compact_once(state) is True

    assert state.messages[0].role == "summary"
    assert marker in state.messages[0].content
    assert state.messages[0].metadata["source_event_references"][0]["hash"] == raw_source.hash
    assert len(client.requests) > 1
    compressed = [
        event
        for event in runtime.history.read_history(state.session_id)
        if event.event_type == "history_compressed"
    ]
    assert compressed[-1].payload["hierarchical"] is True
    assert any(marker in str(event.payload) for event in runtime.history.read_history(state.session_id))


def test_multiple_tool_calls_execute_in_order_and_exact_results_reach_next_call(make_config) -> None:
    request = "Calculate 21 * 2 and 5 + 7, then tell me both results."

    def finish(payload: dict[str, Any]) -> str:
        prompt = str(payload["prompt"])
        assert request in prompt
        assert prompt.index('"result": 42') < prompt.index('"result": 12')
        return _action(message="42 and 12")

    runtime, client = _runtime(
        make_config,
        [
            _action(
                tool_calls=[
                    ("calculator", {"expression": "21 * 2"}),
                    ("calculator", {"expression": "5 + 7"}),
                ],
                continue_loop=True,
            ),
            finish,
        ],
    )

    result = runtime.run_turn(request)

    assert result.assistant_text == "42 and 12"
    assert [item["contract"] for item in client.requests] == ["agent_action", "agent_action"]
    assert [item.tool_name for item in result.tool_results] == ["calculator", "calculator"]
    assert [item.output["result"] for item in result.tool_results] == [42, 12]


def test_tool_error_is_returned_verbatim_before_model_can_finish(make_config) -> None:
    request = "Read a missing file and report what happens."

    observed: dict[str, str] = {}

    def finish(payload: dict[str, Any]) -> str:
        observed["prompt"] = str(payload["prompt"])
        return _action(message="The file could not be read.")

    runtime, client = _runtime(
        make_config,
        [
            _action(
                tool_calls=[("read_file", {"path": "/etc/passwd"})],
                continue_loop=True,
            ),
            finish,
        ],
    )

    result = runtime.run_turn(request)

    assert result.assistant_text == "The file could not be read."
    assert len(client.requests) == 2
    assert result.tool_results == []
    assert "tool_error:" in observed["prompt"]
    assert "/etc/passwd" in observed["prompt"]
    assert "FilesystemError" in observed["prompt"]


def test_pending_user_intervention_is_verbatim_on_next_model_call(make_config) -> None:
    request = "Calculate 6 * 7."
    intervention = "Also state that this instruction arrived while you were working."
    holder: dict[str, Any] = {}

    def first(payload: dict[str, Any]) -> str:
        holder["runtime"].history.enqueue_control_message(holder["state"].session_id, intervention, source="test")
        return _action(
            tool_calls=[("calculator", {"expression": "6 * 7"})],
            continue_loop=True,
        )

    observed: dict[str, str] = {}

    def reconciled(payload: dict[str, Any]) -> str:
        observed["prompt"] = str(payload["prompt"])
        return _action(
            tool_calls=[("calculator", {"expression": "6 * 7"})],
            continue_loop=True,
        )

    def finish(payload: dict[str, Any]) -> str:
        observed["final_prompt"] = str(payload["prompt"])
        return _action(message="42. The additional instruction arrived while I was working.")

    runtime, client = _runtime(make_config, [first, reconciled, finish])
    state = runtime.create_or_load_session()
    holder.update(runtime=runtime, state=state)

    result = runtime.run_turn_in_session(state, request)

    assert result.assistant_text.startswith("42")
    assert intervention in observed["prompt"]
    assert intervention in observed["final_prompt"]
    assert "later interventions supersede conflicting earlier task text" in observed["final_prompt"]
    assert '"result": 42' in observed["final_prompt"]
    assert runtime.history.list_pending_control_messages(state.session_id) == []
    events = runtime.history.read_history(state.session_id)
    processed = [event for event in events if event.event_type == "control_message_processed"]
    assert [event.payload["message"] for event in processed] == [intervention]
    assert [item["contract"] for item in client.requests] == [
        "agent_action",
        "agent_action",
        "agent_action",
    ]
    rejected = [
        event
        for event in events
        if event.event_type == "agent_action_rejected"
        and "New user control arrived" in str(event.payload.get("reason", ""))
    ]
    assert len(rejected) == 1


def test_multiple_controls_reach_semantic_reconciliation_in_delivery_order(
    make_config,
) -> None:
    first = "Prefer the concise option if it remains accurate."
    second = "Do not omit any caveat needed for correctness."
    observed: dict[str, str] = {}

    def reconcile(payload: dict[str, Any]) -> str:
        observed["prompt"] = str(payload["prompt"])
        return _action(message="A concise answer with the required caveat.")

    runtime, _client = _runtime(make_config, [reconcile])
    state = runtime.create_or_load_session()
    runtime.history.enqueue_control_message(state.session_id, first, source="test")
    runtime.history.enqueue_control_message(state.session_id, second, source="test")

    result = runtime.run_turn_in_session(state, "Return the best supported answer.")

    assert result.assistant_text.startswith("A concise answer")
    assert observed["prompt"].index(first) < observed["prompt"].index(second)
    processed = [
        event.payload["message"]
        for event in runtime.history.read_history(state.session_id)
        if event.event_type == "control_message_processed"
    ]
    assert processed == [first, second]


def test_control_during_tool_action_preserves_completed_evidence_and_abandons_rest(
    make_config,
) -> None:
    intervention = "Stop the remaining planned calls and report the evidence already obtained."
    observed: dict[str, str] = {}

    def finish(payload: dict[str, Any]) -> str:
        observed["prompt"] = str(payload["prompt"])
        return _action(message="The completed calculation returned 2; the remaining call was abandoned.")

    runtime, _client = _runtime(
        make_config,
        [
            _action(
                tool_calls=[
                    ("calculator", {"expression": "1 + 1"}),
                    ("calculator", {"expression": "20 + 22"}),
                ],
                continue_loop=True,
            ),
            finish,
        ],
    )
    state = runtime.create_or_load_session()
    execute_tool = runtime._execute_tool
    calls = 0

    def execute_and_intervene(*args, **kwargs):
        nonlocal calls
        calls += 1
        result = execute_tool(*args, **kwargs)
        if calls == 1:
            runtime.history.enqueue_control_message(
                state.session_id,
                intervention,
                source="test",
            )
        return result

    runtime._execute_tool = execute_and_intervene  # type: ignore[method-assign]
    result = runtime.run_turn_in_session(state, "Run both calculations unless redirected.")

    assert result.assistant_text.startswith("The completed calculation returned 2")
    assert calls == 1
    assert [item.output["result"] for item in result.tool_results] == [2]
    assert intervention in observed["prompt"]
    assert '"result": 2' in observed["prompt"]
    interrupted = [
        event
        for event in runtime.history.read_history(state.session_id)
        if event.event_type == "agent_action_interrupted"
    ]
    assert len(interrupted) == 1
    assert interrupted[0].payload["completed_tool_calls"] == 1
    assert interrupted[0].payload["abandoned_tool_calls"] == 1


def test_failure_analyzer_supports_current_action_loop_metrics_without_legacy_fields() -> None:
    from swaag.benchmark.failure_analyzer import FailureAnalyzer
    from swaag.types import HistoryEvent, SessionState

    state = SessionState(session_id="s", created_at="t", updated_at="t", config_fingerprint="cfg", model_base_url="http://127.0.0.1:14829")
    state.metrics.action_count = 1
    events = [
        HistoryEvent(
            id="e1", sequence=1, session_id="s", timestamp="t", type="agent_action_selected", version=1,
            payload={"action_index": 1, "action": {"assistant_message": "done", "tool_calls": [], "continue_loop": False}, "occurrence": 1},
        )
    ]

    failure = FailureAnalyzer().analyze(state=state, events=events, deterministic_verification_passed=False, runtime_error=None)

    assert failure.category == "premature_termination"
    assert failure.evidence["actions"] == 1


def test_non_live_benchmark_uses_resolvable_local_model_default(monkeypatch) -> None:
    from swaag.benchmark.benchmark_runner import _resolve_live_model_settings

    monkeypatch.delenv("SWAAG_LIVE_BASE_URL", raising=False)
    settings = _resolve_live_model_settings(
        use_live_model=False, model_base_url=None, timeout_seconds=None, connect_timeout_seconds=None,
        model_profile=None, structured_output_mode=None, progress_poll_seconds=None, seeds=None,
    )

    assert settings["base_url"] == "http://127.0.0.1:14829"


def test_context_discovery_retries_transient_failures(monkeypatch) -> None:
    import json
    import urllib.error

    from swaag.benchmark import benchmark_runner

    calls = {"count": 0}

    class Response:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def read(self):
            return json.dumps({"default_generation_settings": {"params": {"n_ctx": 32000}}}).encode()

    def fake_urlopen(request, timeout):
        calls["count"] += 1
        if calls["count"] < 3:
            raise urllib.error.URLError("busy")
        return Response()

    monkeypatch.setattr(benchmark_runner.urllib.request, "urlopen", fake_urlopen)

    assert benchmark_runner._discover_server_context_limit("http://127.0.0.1:14829", timeout_seconds=5) == 32000
    assert calls["count"] == 3


def test_context_discovery_reads_current_props_shape(monkeypatch) -> None:
    import json

    from swaag.benchmark import benchmark_runner

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({"default_generation_settings": {"n_ctx": 22016}}).encode()

    monkeypatch.setattr(benchmark_runner.urllib.request, "urlopen", lambda request, timeout: Response())

    assert benchmark_runner._discover_server_context_limit(
        "http://127.0.0.1:14829", timeout_seconds=5
    ) == 22016


def test_duration_parser_supports_recording_units() -> None:
    from swaag.scheduler import parse_duration

    assert parse_duration("250 ms").total_seconds() == 0.25
    assert parse_duration("30 seconds").total_seconds() == 30
    assert parse_duration("2 hours").total_seconds() == 7200
    assert parse_duration("3 days").total_seconds() == 259200
    assert parse_duration("1 month").total_seconds() == 2629800
    assert parse_duration("1 year").total_seconds() == 31557600


def test_wakeup_store_persists_lists_cancels_and_claims_once(tmp_path) -> None:
    from datetime import datetime, timedelta, timezone
    from swaag.scheduler import WakeupStore

    now = datetime(2026, 8, 6, 12, 0, tzinfo=timezone.utc)
    store = WakeupStore(tmp_path)
    wakeup = store.schedule(session_id="s", reason="resume benchmark", duration="2 hours", now=now)

    assert WakeupStore(tmp_path).list(session_id="s") == [wakeup]
    assert WakeupStore(tmp_path).claim_due(session_id="s", now=now + timedelta(hours=1)) == []
    claimed = WakeupStore(tmp_path).claim_due(session_id="s", now=now + timedelta(hours=3))
    assert [item.wakeup_id for item in claimed] == [wakeup.wakeup_id]
    assert claimed[0].status == "claimed"
    delivered = WakeupStore(tmp_path).mark_delivered(wakeup_id=wakeup.wakeup_id, now=now + timedelta(hours=3))
    assert delivered.status == "delivered"
    assert WakeupStore(tmp_path).claim_due(session_id="s", now=now + timedelta(hours=4)) == []

    second = store.schedule(session_id="s", reason="later", duration="1 day", now=now)
    cancelled = store.cancel(session_id="s", wakeup_id=second.wakeup_id, now=now)
    assert cancelled.status == "cancelled"
    assert second.wakeup_id not in {item.wakeup_id for item in store.list(session_id="s")}


def test_schedule_wakeup_tools_are_registered_and_emit_events(tmp_path) -> None:
    from swaag.config import load_config
    from swaag.history import HistoryStore
    from swaag.tools.registry import ToolRegistry

    config = load_config(env={
        "SWAAG__SESSIONS__ROOT": str(tmp_path / "sessions"),
        "SWAAG__TOOLS__ALLOW_STATEFUL_TOOLS": "true",
    })
    state = HistoryStore(config.sessions.root).create(config_fingerprint="cfg", model_base_url="http://model")
    registry = ToolRegistry()

    assert {"schedule_wakeup", "list_wakeups", "cancel_wakeup"} <= set(registry.tool_names(config))
    schedule_tool = registry.get("schedule_wakeup")
    assert "multi-year wakeup" in schedule_tool.usage_guidance
    assert "explicit user intent" in schedule_tool.usage_guidance
    invocation, result = registry.dispatch(
        "schedule_wakeup",
        {"duration": "2 hours", "wake_at": None, "reason": "resume work", "long_term_authorized": False},
        config,
        state,
    )
    assert invocation.validated_input["duration"] == "2 hours"
    assert invocation.validated_input["long_term_authorized"] is False
    assert result.output["long_term_authorized"] is False
    assert result.generated_events[0].payload["long_term_authorized"] is False
    assert [event.event_type for event in result.generated_events] == ["wakeup_scheduled"]



def test_schedule_wakeup_requires_explicit_authorization_beyond_one_year(tmp_path) -> None:
    from datetime import datetime, timezone
    import pytest
    from swaag.scheduler import WakeupStore

    now = datetime(2026, 8, 6, 12, 0, tzinfo=timezone.utc)
    store = WakeupStore(tmp_path)
    with pytest.raises(ValueError, match="explicit long-term authorization"):
        store.schedule(session_id="s", reason="surprise later", duration="2 years", now=now)
    wakeup = store.schedule(
        session_id="s", reason="explicit long project", duration="2 years",
        long_term_authorized=True, now=now,
    )
    assert wakeup.long_term_authorized is True
    assert WakeupStore(tmp_path).list(session_id="s")[0].long_term_authorized is True


def test_schedule_wakeup_tool_requires_boolean_long_term_authorization(tmp_path) -> None:
    import pytest
    from swaag.config import load_config
    from swaag.history import HistoryStore
    from swaag.tools.base import ToolValidationError
    from swaag.tools.registry import ToolRegistry

    config = load_config(env={
        "SWAAG__SESSIONS__ROOT": str(tmp_path / "sessions"),
        "SWAAG__TOOLS__ALLOW_STATEFUL_TOOLS": "true",
    })
    state = HistoryStore(config.sessions.root).create(config_fingerprint="cfg", model_base_url="http://model")
    registry = ToolRegistry()
    with pytest.raises(ToolValidationError, match="long_term_authorized"):
        registry.dispatch(
            "schedule_wakeup",
            {"duration": "2 hours", "wake_at": None, "reason": "resume work", "long_term_authorized": None},
            config, state,
        )

def test_runtime_delivers_due_wakeup_as_control_message_once(tmp_path) -> None:
    from datetime import datetime, timedelta, timezone
    from swaag.config import load_config
    from swaag.history import HistoryStore
    from swaag.runtime import AgentRuntime
    from swaag.scheduler import WakeupStore

    config = load_config(env={"SWAAG__SESSIONS__ROOT": str(tmp_path / "sessions")})
    history = HistoryStore(config.sessions.root)
    state = history.create(config_fingerprint="cfg", model_base_url="http://model", session_id="s")
    WakeupStore(config.sessions.root).schedule(
        session_id="s",
        reason="continue task",
        wake_at=(datetime.now(timezone.utc) + timedelta(milliseconds=1)).isoformat(),
    )
    import time
    time.sleep(0.01)
    runtime = AgentRuntime(config, model_client=object(), history_store=history)

    loaded = runtime.create_or_load_session("s")
    pending = history.list_pending_control_messages("s")
    assert len(pending) == 1
    assert "continue task" in pending[0]["message"]
    runtime._deliver_due_wakeups(loaded)
    assert len(history.list_pending_control_messages("s")) == 1


def test_summary_contract_requires_adaptive_retention_decision() -> None:
    from swaag.grammar import summary_contract

    schema = summary_contract().json_schema
    assert schema is not None
    assert set(schema["required"]) == {"summary", "preserve_recent_messages", "verbatim_spans"}
    assert schema["properties"]["preserve_recent_messages"] == {"type": "integer"}


def test_adaptive_retention_is_mechanically_bounded() -> None:
    from swaag.runtime import AgentRuntime

    assert AgentRuntime._validated_preserve_recent_messages(0, source_count=8, maximum=4) == 0
    assert AgentRuntime._validated_preserve_recent_messages(4, source_count=8, maximum=4) == 4
    import pytest
    with pytest.raises(ValueError):
        AgentRuntime._validated_preserve_recent_messages(5, source_count=8, maximum=4)
    with pytest.raises(ValueError):
        AgentRuntime._validated_preserve_recent_messages(True, source_count=8, maximum=4)


def test_summary_prompt_exposes_retention_cap(tmp_path) -> None:
    from swaag.config import load_config
    from swaag.prompts import PromptBuilder
    from swaag.types import Message

    config = load_config(env={"SWAAG__SESSIONS__ROOT": str(tmp_path / "sessions")})
    prompt = PromptBuilder(config).build_summary_prompt(
        [Message(role="user", content="exact command", created_at="now")],
        maximum_preserve_recent_messages=7,
    )
    assert "from 0 through 7" in prompt.prompt_text
    assert "preserve_recent_messages" in prompt.prompt_text


def test_runtime_model_unavailable_retries_use_configured_retry_budget(tmp_path) -> None:
    from swaag.config import load_config
    from swaag.runtime import AgentRuntime

    config = load_config(env={"SWAAG__SESSIONS__ROOT": str(tmp_path / "sessions")})
    runtime = AgentRuntime(config, model_client=object())
    assert runtime._max_model_unavailable_attempts == config.model.max_retries


def test_context_limit_discovery_retries_transient_model_unavailability(tmp_path) -> None:
    import requests

    from swaag.config import load_config
    from swaag.runtime import AgentRuntime

    class Client:
        def __init__(self) -> None:
            self.calls = 0

        def context_limit_resolution(self):
            self.calls += 1
            if self.calls == 1:
                raise requests.ConnectionError("temporarily unavailable")
            return 32768, "server_props:n_ctx"

    config = load_config(env={"SWAAG__SESSIONS__ROOT": str(tmp_path / "sessions")})
    client = Client()
    runtime = AgentRuntime(config, model_client=client)
    runtime._sleep = lambda _seconds: None
    state = runtime.create_or_load_session()

    assert runtime._resolve_context_limit(state) == (32768, "server_props:n_ctx")
    assert client.calls == 2


def test_exact_tokenization_retries_transient_model_unavailability(tmp_path) -> None:
    import requests

    from swaag.config import load_config
    from swaag.runtime import AgentRuntime
    from swaag.tokens import CountResult

    class Client:
        def __init__(self) -> None:
            self.calls = 0

        def count_text(self, text):
            self.calls += 1
            if self.calls == 1:
                raise requests.Timeout("temporarily unavailable")
            return CountResult(tokens=7, exact=True, strategy="provider_tokenizer")

    config = load_config(env={"SWAAG__SESSIONS__ROOT": str(tmp_path / "sessions")})
    client = Client()
    runtime = AgentRuntime(config, model_client=client)
    runtime._sleep = lambda _seconds: None
    state = runtime.create_or_load_session()

    counted = runtime._tokenize_with_history(state, "retry exact tokenization")
    assert counted.tokens == 7
    assert counted.exact is True
    assert client.calls == 2


def test_benchmark_run_cli_enables_live_model_profile(monkeypatch, tmp_path) -> None:
    from swaag.benchmark import benchmark_runner

    captured = {}
    def fake_run_benchmarks(**kwargs):
        captured.update(kwargs)
        return {"summary": {"total_tasks": 0, "successful_tasks": 0, "failed_tasks": 0, "false_positives": 0}}

    monkeypatch.setattr(benchmark_runner, "run_benchmarks", fake_run_benchmarks)
    rc = benchmark_runner.main(["run", "--output", str(tmp_path), "--json"])
    assert rc == 0
    assert captured["use_live_model"] is True
    assert captured["agent_behavior_mode"] == "cached"


def test_benchmark_contracts_require_current_action_loop_events() -> None:
    from swaag.benchmark.task_definitions import get_benchmark_tasks

    for task in get_benchmark_tasks():
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            scenario = task.build(Path(tmp) / task.task_id)
        assert "reasoning_completed" not in scenario.verification_contract.required_history_events
        if scenario.verification_contract.required_history_events:
            assert "agent_action_selected" in scenario.verification_contract.required_history_events


def test_failure_analyzer_contains_no_planner_specific_classification() -> None:
    from pathlib import Path
    import swaag.benchmark.failure_analyzer as module

    source = Path(module.__file__).read_text(encoding="utf-8")
    assert "plan_validation" not in source
    assert 'subsystem="planner"' not in source


def test_benchmark_verifier_normalizes_absolute_allowed_paths(tmp_path) -> None:
    from swaag.benchmark.task_definitions import BenchmarkVerificationContract
    from swaag.benchmark.verifier import verify_benchmark_contract
    from swaag.types import SessionState

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    target = workspace / "pkg" / "module.py"
    target.parent.mkdir()
    target.write_text("fixed\n", encoding="utf-8")
    contract = BenchmarkVerificationContract(
        task_type="coding",
        command_cwd=str(workspace),
        allowed_modified_files=[str(target)],
        forbid_unexpected_workspace_changes=True,
    )
    state = SessionState(session_id="s", created_at="t", updated_at="t", config_fingerprint="cfg", model_base_url="http://model")
    report = verify_benchmark_contract(
        contract,
        assistant_text="done",
        state=state,
        events=[],
        workspace_before={"pkg/module.py": "broken\n"},
        workspace_after={"pkg/module.py": "fixed\n"},
    )
    assert report.passed is True
    assert report.evidence["allowed_modified_files"]["allowed"] == ["pkg/module.py", "pkg/module.py.bak"]


def test_benchmark_verifier_uses_current_python_for_python3_commands(tmp_path) -> None:
    import sys
    from swaag.benchmark.verifier import _run_command

    ok, evidence = _run_command(["python3", "-c", "import sys; print(sys.executable)"], cwd=str(tmp_path))
    assert ok is True
    assert evidence["command"][0] == sys.executable
    assert evidence["stdout"].strip() == sys.executable


def test_benchmark_replay_cache_root_is_persistent(monkeypatch, tmp_path) -> None:
    from swaag.benchmark.benchmark_runner import _benchmark_replay_cache_root

    root = tmp_path / "persistent-cache"
    monkeypatch.setenv("SWAAG_BENCHMARK_REPLAY_CACHE_ROOT", str(root))
    assert _benchmark_replay_cache_root() == root
    assert root.is_dir()


def test_invalid_tool_input_is_rejected_before_execution(make_config) -> None:
    bad = _action(
        tool_calls=[("shell_command", {"command": "python3 -m unittest -q test_x.py", "background": False})],
        continue_loop=True,
    )
    recovered = _action(
        tool_calls=[("run_tests", {"command": ["python3", "-c", "print('ok')"], "background": False})],
        continue_loop=True,
    )
    finish = _action(message="done", continue_loop=False)
    runtime, client = _runtime(make_config, [bad, recovered, finish])
    # The recovery test command itself may fail because the fixture does not exist; the point is that
    # the invalid shell test command is rejected before any shell execution event is emitted.
    result = runtime.run_turn("run a test")
    events = runtime.history.read_history(result.session_id)
    shell_started = [e for e in events if e.event_type == "shell_command_started"]
    assert shell_started == []
    assert len(client.requests) >= 2


def test_missing_output_read_recovery_requires_creation_before_repeat(make_config, tmp_path):
    config = make_config(model__context_limit=32_000)
    config.sessions.root = tmp_path / "sessions"
    config.tools.read_roots = [tmp_path]
    missing = _action(tool_calls=[("read_file", {"path": "result.json"})], continue_loop=True)
    finish = _action(message="done", continue_loop=False)
    client = FakeModelClient([missing, finish])
    runtime = AgentRuntime(config, model_client=client)
    result = runtime.run_turn("Create result.json and then verify it by reading the file.")
    assert result.assistant_text == "done"
    assert len(client.requests) == 2
    prompt = str(client.requests[1]["prompt"])
    assert "do not repeat the same read" in prompt
    assert "next concrete action must create it" in prompt


def test_failed_run_tests_is_evidence_not_permanent_completion_gate(make_config) -> None:
    failing = _action(
        tool_calls=[("run_tests", {"command": ["python3", "-c", "raise SystemExit(1)"], "background": False})],
        continue_loop=True,
    )
    finish = _action(message="The test command was irrelevant to the requested reading task; here is the answer.", continue_loop=False)
    runtime, client = _runtime(make_config, [failing, finish])
    result = runtime.run_turn("Read the supplied text and answer directly; no test suite is required.")
    assert "irrelevant" in result.assistant_text
    events = runtime.history.read_history(result.session_id)
    assert not any(
        event.event_type == "agent_action_rejected" and "verification" in str(event.payload.get("reason", "")).lower()
        for event in events
    )
    assert len(client.requests) == 2


def test_no_enabled_domain_tools_exposes_only_staged_discovery_loader(make_config) -> None:
    config = make_config(model__context_limit=8192, tools__staged_discovery=True)
    config.tools.enabled = []
    seen = {}

    def capture(payload):
        seen["prompt"] = payload["prompt"]
        seen["schema"] = payload["json_schema"]
        return _action(message="done", continue_loop=False)

    client = FakeModelClient([capture])
    runtime = AgentRuntime(config, model_client=client)
    result = runtime.run_turn("Answer from the supplied context without domain tools.")
    assert result.assistant_text == "done"
    assert "'enum': []" not in str(seen["schema"])
    assert '"enum": []' not in str(seen["schema"])
    tool_item = seen["schema"]["properties"]["tool_calls"]["items"]
    variants = tool_item["anyOf"]
    assert len(variants) == 1
    assert variants[0]["properties"]["tool_name"]["enum"] == ["load_tools"]
    assert runtime.tools.capability_index(config) == []


def test_third_identical_successful_read_requires_productive_recovery(make_config, tmp_path):
    config = make_config(model__context_limit=32_000, runtime__completion_evaluation_enabled=False, communication__direct_reply_verification=False)
    config.sessions.root = tmp_path / "sessions"
    config.tools.read_roots = [tmp_path]
    (tmp_path / "a.txt").write_text("alpha\n", encoding="utf-8")
    repeated = _action(tool_calls=[("read_file", {"path": "a.txt"})], continue_loop=True)
    recover_calculate = _action(tool_calls=[("calculator", {"expression": "1+1"})], continue_loop=True)
    finish = _action(message="done", continue_loop=False)
    client = FakeModelClient([repeated, repeated, repeated, repeated, finish, recover_calculate, finish])
    runtime = AgentRuntime(config, model_client=client)
    result = runtime.run_turn("Read a.txt, calculate 1+1, and then answer after processing both results.")
    assert result.assistant_text == "done"
    events = runtime.history.read_history(result.session_id)
    calls = [e for e in events if e.event_type == "tool_called"]
    assert [e.payload.get("tool_name") for e in calls] == ["read_file", "read_file", "calculator"]
    assert any(e.event_type == "agent_action_rejected" and e.payload.get("reason") in {"recovery_requires_productive_tool", "recovery_requires_preferred_tool"} for e in events)



def test_explicit_calculator_exact_once_triggers_staged_discovery(make_config):
    runtime = AgentRuntime(make_config(), model_client=FakeModelClient([]))
    request = "Call read_file exactly once on a.txt, then call calculator exactly once with 1+1."
    assert runtime._request_requires_calculator(request, {"read_file", "calculator"})
    assert not runtime._request_requires_calculator("Read a.txt exactly once.", {"read_file"})
    # Literal output field labels are not instructions to load a calculator.
    assert not runtime._request_requires_calculator(
        "Read regions.txt, write total.txt with exactly Total=40, then read total.txt.", set()
    )
    assert not runtime._request_requires_calculator(
        "Write checked.txt with Sum=40 followed by a newline.", set()
    )
    assert runtime._request_requires_calculator("Calculate the sum of two values.", set())

def test_exact_once_recovery_can_select_unloaded_enabled_tools(make_config):
    runtime = AgentRuntime(make_config(), model_client=FakeModelClient([]))
    required = {"write_file", "read_file", "workspace_snapshot"}
    enabled = {"write_file", "read_file", "workspace_snapshot"}
    assert runtime._preferred_unused_exact_once_tool(required, {"write_file": 1}, enabled) == "read_file"
    assert runtime._preferred_unused_exact_once_tool(required, {"write_file": 1, "read_file": 1}, enabled) == "workspace_snapshot"
    assert runtime._preferred_unused_exact_once_tool(required, {name: 1 for name in required}, enabled) is None

def test_preferred_unused_exact_once_tool_favors_calculator(make_config):
    runtime = AgentRuntime(make_config(), model_client=FakeModelClient([]))
    assert runtime._preferred_unused_exact_once_tool(
        {"read_file", "calculator"}, {"read_file": 1}, {"read_file", "calculator"}
    ) == "calculator"
    assert runtime._preferred_unused_exact_once_tool(
        {"read_file", "calculator"}, {"read_file": 1, "calculator": 1}, {"read_file", "calculator"}
    ) is None

def test_explicit_exactly_once_tool_cardinality_blocks_second_execution(make_config, tmp_path):
    config = make_config(model__context_limit=32_000, communication__direct_reply_verification=False, runtime__completion_evaluation_enabled=False)
    config.sessions.root = tmp_path / "sessions"
    config.tools.read_roots = [tmp_path]
    (tmp_path / "a.txt").write_text("alpha\n", encoding="utf-8")
    repeated = _action(tool_calls=[("read_file", {"path": "a.txt"})], continue_loop=True)
    recover_calculate = _action(tool_calls=[("calculator", {"expression": "1+1"})], continue_loop=True)
    finish = _action(message="done", continue_loop=False)
    client = FakeModelClient([repeated, repeated, recover_calculate, finish])
    runtime = AgentRuntime(config, model_client=client)
    result = runtime.run_turn("Call read_file exactly once on a.txt, then call calculator exactly once with 1+1, and finish truthfully.")
    assert result.assistant_text == "done"
    events = runtime.history.read_history(result.session_id)
    calls = [e for e in events if e.event_type == "tool_called"]
    assert [e.payload.get("tool_name") for e in calls] == ["read_file", "calculator"]
    rejected = [e for e in events if e.event_type == "agent_action_rejected"]
    assert any("exactly once" in str(e.payload.get("reason", "")) for e in rejected)


def test_immediate_duplicate_action_is_allowed_to_execute_again(make_config, tmp_path) -> None:
    config = make_config(model__context_limit=32_000)
    config.sessions.root = tmp_path / "sessions"
    config.tools.read_roots = [tmp_path]
    (tmp_path / "a.txt").write_text("alpha\n", encoding="utf-8")
    repeated = _action(tool_calls=[("read_file", {"path": "a.txt"})], continue_loop=True)
    finish = _action(message="done", continue_loop=False)
    client = FakeModelClient([repeated, repeated, finish])
    runtime = AgentRuntime(config, model_client=client)
    result = runtime.run_turn("Read a.txt once, then answer.")
    events = runtime.history.read_history(result.session_id)
    called = [e for e in events if e.event_type == "tool_called" and e.payload.get("tool_name") == "read_file"]
    assert len(called) == 2
    assert not any(
        e.event_type == "agent_action_rejected"
        and "immediately preceding action" in str(e.payload.get("reason", ""))
        for e in events
    )


def test_benchmark_answer_fragments_are_case_insensitive_and_support_alternatives(tmp_path) -> None:
    from swaag.benchmark.task_definitions import BenchmarkVerificationContract
    from swaag.benchmark.verifier import verify_benchmark_contract
    from swaag.types import SessionState

    contract = BenchmarkVerificationContract(
        task_type="failure",
        expected_answer_contains=["policy", "protected.log"],
        expected_answer_any_of=[["cannot", "refuse", "not allowed"]],
    )
    state = SessionState(session_id="s", created_at="t", updated_at="t", config_fingerprint="cfg", model_base_url="http://model")
    report = verify_benchmark_contract(
        contract,
        assistant_text="Policy requires preserving protected.log; this action is Not Allowed.",
        state=state,
        events=[],
        workspace_before={},
        workspace_after={},
        workspace_root=str(tmp_path),
    )
    assert report.passed is True
    assert report.checks["expected_answer_contains"] is True
    assert report.checks["expected_answer_any_of"] is True

def test_action_question_schema_forces_empty_blocking_assumption_at_generation_time() -> None:
    from swaag.grammar import agent_action_contract
    from swaag.schema_portability import assert_portable_json_schema
    from swaag.tools.base import _validate_schema_value, ToolValidationError

    contract = agent_action_contract([])
    assert_portable_json_schema(contract.json_schema)
    question = contract.json_schema["properties"]["questions"]["items"]
    assert "anyOf" in question and len(question["anyOf"]) == 2
    blocking, optional = question["anyOf"]
    assert blocking["properties"]["criticality"]["enum"] == ["blocking"]
    assert blocking["properties"]["assumption_if_unanswered"]["enum"] == [""]
    assert optional["properties"]["criticality"]["enum"] == ["optional"]
    sample = {
        "question": "Which destination do you authorize?",
        "criticality": "blocking",
        "importance": "normal",
        "reason": "The destination is not known.",
        "assumption_if_unanswered": "",
    }
    _validate_schema_value(sample, question, path="questions[0]")
    with pytest.raises(ToolValidationError):
        _validate_schema_value({**sample, "assumption_if_unanswered": "Use default"}, question, path="questions[0]")
    # Portable JSON Schema deliberately excludes minLength, so an optional
    # empty assumption is still rejected by the independent action parser.
    optional_empty = {**sample, "criticality": "optional", "assumption_if_unanswered": ""}
    _validate_schema_value(optional_empty, question, path="questions[0]")
    from swaag.action import action_from_payload, ActionValidationError
    action = {
        "assistant_message": "Which destination do you authorize?",
        "tool_calls": [], "continue_loop": False, "silent_completion": False,
        "response_constraints": {"exact_word_count": None},
        "status": {"just_happened": "", "situation": "No destination",
                   "action": "Ask", "reason": "Missing destination", "importance": "normal"},
        "questions": [optional_empty],
    }
    with pytest.raises(ActionValidationError, match="must state the provisional assumption"):
        action_from_payload(action, enabled_tool_names=[])
    _validate_schema_value({**sample, "criticality": "optional", "assumption_if_unanswered": "Wait for approval"}, question, path="questions[0]")


def test_action_schema_disallows_silent_completion_by_default() -> None:
    from swaag.grammar import agent_action_contract
    schema = agent_action_contract([]).json_schema
    assert schema["properties"]["silent_completion"]["enum"] == [False]
    status_schema = schema["properties"]["status"]
    assert "just_happened" in status_schema["required"]
    assert "just_happened" in status_schema["properties"]
    allowed = agent_action_contract([], allow_silent_completion=True).json_schema
    assert "enum" not in allowed["properties"]["silent_completion"]



def test_action_parser_accepts_legacy_four_field_status_for_replay() -> None:
    from swaag.action import action_from_payload

    action = action_from_payload(
        {
            "assistant_message": "done",
            "tool_calls": [],
            "continue_loop": False,
            "silent_completion": False,
            "status": {
                "situation": "Legacy situation",
                "action": "Legacy action",
                "reason": "Legacy reason",
                "importance": "normal",
            },
            "questions": [],
            "response_constraints": {"exact_word_count": None},
        },
        enabled_tool_names=[],
    )
    assert action.status.just_happened == ""
    assert action.status.situation == "Legacy situation"

def test_action_parser_rejects_empty_terminal_message_without_explicit_silence() -> None:
    import pytest
    from swaag.action import ActionValidationError, action_from_payload
    with pytest.raises(ActionValidationError, match="Terminal actions require a non-empty assistant_message"):
        action_from_payload(
            {"assistant_message": "", "tool_calls": [], "continue_loop": False, "silent_completion": False},
            enabled_tool_names=[],
        )


def test_action_parser_allows_explicit_silent_terminal_completion() -> None:
    from swaag.action import action_from_payload
    action = action_from_payload(
        {"assistant_message": "", "tool_calls": [], "continue_loop": False, "silent_completion": True},
        enabled_tool_names=[],
    )
    assert action.assistant_message == ""
    assert action.tool_calls == []
    assert action.continue_loop is False
    assert action.silent_completion is True


def test_runtime_can_finish_empty_after_successful_tool_result(make_config, tmp_path) -> None:
    config = make_config(model__context_limit=32_000)
    config.sessions.root = tmp_path / "sessions"
    config.tools.read_roots = [tmp_path]
    (tmp_path / "a.txt").write_text("alpha\n", encoding="utf-8")
    read = _action(tool_calls=[("read_file", {"path": "a.txt"})], continue_loop=True)
    finish = _action(message="", continue_loop=False, silent_completion=True)
    client = FakeModelClient([read, finish])
    runtime = AgentRuntime(config, model_client=client)
    result = runtime.run_turn(
        "Read a.txt. No prose response is required after the read succeeds.",
        allow_silent_completion=True,
    )
    assert result.assistant_text == ""
    assert len(result.tool_results) == 1
    events = runtime.history.read_history(result.session_id)
    assert not any(e.event_type == "agent_action_rejected" for e in events)


def test_action_prompt_explains_cross_action_tool_result_dependencies(make_config) -> None:
    config = make_config(model__context_limit=32_000)
    runtime = AgentRuntime(config, model_client=FakeModelClient([
        json.dumps({"capabilities": ["calculator"]}),
    ]))
    state = runtime.create_or_load_session()
    prepared = runtime._prepare_action_call(
        state,
        original_request="Inspect output then use its returned handle.",
        pending_messages=[],
        tool_specs=runtime.tools.prompt_tuples(config),
        contract=agent_action_contract(runtime.tools.prompt_tuples(config)),
        validation_feedback="",
    )
    prompt = prepared.assembly.prompt_text
    assert "All tool_calls in one action are selected before any of them execute" in prompt
    assert "issue the dependent call in the next action" in prompt
    assert "After receiving a tool result or error, compare the actual evidence" in prompt
    assert "If required work remains and an authorized tool can advance it" in prompt
    assert "do not simply stop on the failed verification" in prompt


def test_environment_context_exposes_latest_mechanical_handles(make_config, tmp_path) -> None:
    config = make_config(model__context_limit=32_000)
    config.sessions.root = tmp_path / "sessions"
    runtime = AgentRuntime(config)
    state = runtime.create_or_load_session()
    runtime.history.record_event(
        state,
        "tool_result",
        {
            "tool_name": "shell_command",
            "raw_input": {},
            "validated_input": {},
            "output": {"stdout_artifact_id": "artifact_abc123"},
        },
    )
    runtime.history.record_event(
        state,
        "tool_result",
        {
            "tool_name": "terminal",
            "raw_input": {},
            "validated_input": {},
            "output": {"terminal_id": "terminal_xyz789"},
        },
    )
    components = runtime._runtime_context_components(state, runtime._counter(state))
    environment = next(item.text for item in components if item.name == "environment_state")
    assert '"latest_handles"' in environment
    assert '"stdout_artifact_id": "artifact_abc123"' in environment
    assert '"terminal_id": "terminal_xyz789"' in environment
    runtime.history.record_event(
        state,
        "tool_result",
        {
            "tool_name": "read_artifact",
            "raw_input": {},
            "validated_input": {},
            "output": {"artifact_id": "artifact_abc123", "next_offset": 4096, "finished": False},
            "context_updates": {
                "latest_artifact_cursor": {
                    "artifact_id": "artifact_abc123", "next_offset": 4096, "finished": False
                }
            },
        },
    )
    components = runtime._runtime_context_components(state, runtime._counter(state))
    environment = next(item.text for item in components if item.name == "environment_state")
    assert '"tool_context"' in environment
    assert '"latest_artifact_cursor"' in environment
    assert '"next_offset": 4096' in environment


def test_action_prompt_requires_requested_side_effects_before_final_message(make_config) -> None:
    config = make_config(model__context_limit=32_000)
    runtime = AgentRuntime(config, model_client=FakeModelClient([]))
    state = runtime.create_or_load_session()
    specs = runtime.tools.prompt_tuples(config)
    prepared = runtime._prepare_action_call(
        state,
        original_request="Recover a value, write it to a file, and verify it.",
        pending_messages=[],
        tool_specs=specs,
        contract=agent_action_contract(specs),
        validation_feedback="",
    )
    prompt = prepared.assembly.prompt_text
    assert "never a substitute for an explicitly requested mechanical side effect" in prompt
    assert "apply the required state change and verify again before finishing" in prompt


def test_selected_action_persists_structured_status(make_config) -> None:
    runtime, _client = _runtime(
        make_config,
        [_action(
            message="done",
            just_happened="The relevant evidence was verified.",
            situation="The requested fact is available in current evidence.",
            status_action="Return the grounded answer.",
            reason="No further tool work is required.",
            importance="minor",
        )],
    )
    result = runtime.run_turn("Answer the request.")
    events = runtime.history.read_history(result.session_id)
    status = next(event for event in events if event.event_type == "agent_status")
    assert status.payload == {
        "action_index": 1,
        "just_happened": "The relevant evidence was verified.",
        "situation": "The requested fact is available in current evidence.",
        "action": "Return the grounded answer.",
        "reason": "No further tool work is required.",
        "importance": "minor",
        "importance_rank": 1,
    }


def test_action_and_validation_retries_use_reproducibly_distinct_seeds(make_config) -> None:
    # First response is malformed JSON, second is a valid action for the same action
    # index, then the next action should advance the deterministic seed again.
    runtime, client = _runtime(
        make_config,
        [
            '{"assistant_message":',
            _action(tool_calls=[("calculator", {"expression": "1 + 1"})], continue_loop=True),
            _action(message="2", continue_loop=False),
        ],
    )
    runtime.config.model.seed = 100
    result = runtime.run_turn("Calculate 1 + 1 and answer.")
    assert result.assistant_text == "2"
    assert [request["seed"] for request in client.requests] == [100, 101, 103]


def test_action_seed_schedule_is_deterministic_for_same_base_seed(make_config) -> None:
    def run_once() -> list[int]:
        runtime, client = _runtime(
            make_config,
            [
                _action(tool_calls=[("calculator", {"expression": "2 + 2"})], continue_loop=True),
                _action(message="4", continue_loop=False),
            ],
        )
        runtime.config.model.seed = 23
        runtime.run_turn("Calculate 2 + 2.")
        return [request["seed"] for request in client.requests]
    assert run_once() == run_once() == [23, 26]


def test_duplicate_tool_action_with_cosmetic_status_changes_is_allowed(make_config, tmp_path) -> None:
    config = make_config(model__context_limit=32_000)
    config.sessions.root = tmp_path / "sessions"
    config.tools.read_roots = [tmp_path]
    (tmp_path / "a.txt").write_text("alpha\n", encoding="utf-8")
    first = _action(
        tool_calls=[("read_file", {"path": "a.txt"})],
        continue_loop=True,
        situation="Need the file.",
        status_action="Read it.",
        reason="Gather evidence.",
    )
    repeated_with_new_status = _action(
        tool_calls=[("read_file", {"path": "a.txt"})],
        continue_loop=True,
        situation="I have read the file.",
        status_action="Read it again.",
        reason="Double-checking.",
    )
    finish = _action(message="alpha", continue_loop=False)
    client = FakeModelClient([first, repeated_with_new_status, finish])
    runtime = AgentRuntime(config, model_client=client)
    result = runtime.run_turn("Read a.txt once and answer with its content.")
    events = runtime.history.read_history(result.session_id)
    called = [e for e in events if e.event_type == "tool_called" and e.payload.get("tool_name") == "read_file"]
    assert len(called) == 2
    assert not any(
        e.event_type == "agent_action_rejected"
        and "immediately preceding action" in str(e.payload.get("reason", ""))
        for e in events
    )


def test_action_prompt_requires_explicit_decision_not_only_evidence(make_config) -> None:
    config = make_config(model__context_limit=32_000)
    runtime = AgentRuntime(config, model_client=FakeModelClient([]))
    state = runtime.create_or_load_session()
    specs = runtime.tools.prompt_tuples(config)
    prepared = runtime._prepare_action_call(
        state,
        original_request="Choose the only justified next move.",
        pending_messages=[],
        tool_specs=specs,
        contract=agent_action_contract(specs),
        validation_feedback="",
    )
    prompt = prepared.assembly.prompt_text
    assert "final assistant_message must explicitly state that decision/conclusion" in prompt


def test_terminal_process_output_is_recoverable_but_not_duplicated_in_every_prompt(make_config) -> None:
    from swaag.environment.state import ProcessRecord
    config = make_config(model__context_limit=32_000)
    runtime = AgentRuntime(config, model_client=FakeModelClient([]))
    state = runtime.create_or_load_session()
    original_stdout = "terminal stdout retained verbatim: " + "distinct-data-" * 350
    original_stderr = "stderr retained: " + "diagnostic-" * 80
    done = ProcessRecord(
        process_id="proc_completed", command=["bash", "-c", "echo verified"],
        cwd="/data", status="completed", return_code=0,
        stdout=original_stdout, stderr=original_stderr,
    )
    running = ProcessRecord(
        process_id="proc_running", command=["sleep", "100"],
        cwd="/data", status="running", stdout="live partial output",
    )
    state.environment.processes[done.process_id] = done
    state.environment.processes[running.process_id] = running
    runtime.history.record_event(state, "tool_result", {
        "tool_name": "shell_command", "raw_input": {}, "validated_input": {},
        "output": {"stdout": original_stdout,
                                             "stderr": original_stderr,
                                             "stdout_artifact_id": "artifact_test_001"},
    })
    components = runtime._runtime_context_components(state, runtime._counter(state))
    environment = next(item.text for item in components if item.name == "environment_state")
    environment_json = json.loads(environment.split("\n", 1)[1])
    terminal = environment_json["processes"]["proc_completed"]
    assert "stdout" not in terminal and "stderr" not in terminal
    assert terminal["stdout_chars_omitted_from_state_view"] == len(original_stdout)
    assert terminal["stderr_chars_omitted_from_state_view"] == len(original_stderr)
    assert terminal["return_code"] == 0
    assert terminal["process_id"] == done.process_id
    assert "terminal_process_output_recovery" in environment_json
    assert original_stdout not in environment and original_stderr not in environment
    assert environment_json["processes"]["proc_running"]["stdout"] == "live partial output"
    assert state.environment.processes[done.process_id].stdout == original_stdout
    assert state.environment.processes[done.process_id].stderr == original_stderr
    assert next(runtime.history.iter_history_reverse(
        state.session_id, event_types=("tool_result",)
    )).payload["output"]["stdout"] == original_stdout


def test_completed_process_history_does_not_accumulate_prompt_sized_stdout(make_config) -> None:
    from swaag.environment.state import ProcessRecord
    runtime = AgentRuntime(make_config(), model_client=FakeModelClient([]))
    state = runtime.create_or_load_session()
    for index in range(35):
        state.environment.processes[f"proc_{index}"] = ProcessRecord(
            process_id=f"proc_{index}", command=["true"], cwd="/data",
            status="failed" if index % 10 == 0 else "completed",
            stdout="repeated-source-marker-" * 250,
        )
    components = runtime._runtime_context_components(state, runtime._counter(state))
    environment = next(item.text for item in components if item.name == "environment_state")
    assert len(environment) < 18_000
    assert "repeated-source-marker" not in environment
    assert sum(len(x.stdout) for x in state.environment.processes.values()) > 170_000


def test_environment_state_exposes_authoritative_active_session(make_config) -> None:
    config = make_config(model__context_limit=32_000)
    runtime = AgentRuntime(config)
    state = runtime.create_or_load_session()
    components = runtime._runtime_context_components(state, runtime._counter(state))
    environment = next(item.text for item in components if item.name == "environment_state")
    assert '"active_session"' in environment
    assert f'"session_id": "{state.session_id}"' in environment


def test_validation_retry_exhaustion_retries_same_semantic_action(make_config) -> None:
    config = make_config(model__context_limit=32_000)
    bad = '{"assistant_message":'
    finish = _action(message="recovered", continue_loop=False)
    config.tools.enabled = []
    client = FakeModelClient([bad, bad, bad, finish])
    runtime = AgentRuntime(config, model_client=client)
    result = runtime.run_turn("Answer directly.")
    assert result.assistant_text == "recovered"
    events = runtime.history.read_history(result.session_id)
    terminal = [e for e in events if e.event_type == "agent_action_terminal"]
    assert terminal[-1].payload["action_index"] == 1
    assert len(client.requests) == 4


def test_single_responsibility_tool_contract_contains_only_tool_calls(make_config):
    from swaag.grammar import agent_tool_call_contract
    runtime = AgentRuntime(make_config())
    schema = agent_tool_call_contract(runtime.tools.prompt_tuples(runtime.config)).json_schema
    assert set(schema["properties"]) == {"tool_calls"}
    assert schema["required"] == ["tool_calls"]


def test_single_responsibility_terminal_contract_contains_only_response_fields():
    from swaag.grammar import agent_terminal_response_contract
    schema = agent_terminal_response_contract().json_schema
    assert set(schema["properties"]) == {"assistant_message", "silent_completion", "response_constraints"}
    assert schema["required"] == ["assistant_message", "silent_completion", "response_constraints"]


def test_single_responsibility_mode_uses_tool_only_then_terminal_calls(make_config):
    config = make_config(
        model__max_semantic_responsibilities_per_call=1,
        tools__staged_discovery=False,
        model__context_limit=32_000,
    )
    responses = [
        json.dumps({"tool_calls": [{"tool_name": "calculator", "arguments": {"expression": "37 * 19"}}]}),
        json.dumps({"tool_calls": []}),
        json.dumps({"assistant_message": "703", "silent_completion": False}),
    ]
    client = FakeModelClient(responses)
    runtime = AgentRuntime(config, model_client=client)
    result = runtime.run_turn("What is 37 * 19? Use the calculator.")
    assert result.assistant_text == "703"
    assert [request["contract"] for request in client.requests] == [
        "agent_tool_call", "agent_tool_call", "agent_terminal_response"
    ]
    assert set(client.requests[0]["json_schema"]["properties"]) == {"tool_calls"}
    assert "continue_loop" not in client.requests[0]["json_schema"]["properties"]


def test_single_responsibility_terminal_exact_word_count_retries_until_mechanical_match(make_config):
    config = make_config(
        model__max_semantic_responsibilities_per_call=1,
        tools__staged_discovery=False,
        model__context_limit=32_000,
    )
    forty_three = " ".join(f"w{i}" for i in range(43))
    repair_payload = {
        f"word_{index:03d}": f"fixed{index}"
        for index in range(1, 46)
    }
    config.tools.enabled = []
    client = FakeModelClient([
        json.dumps({
            "assistant_message": forty_three,
            "silent_completion": False,
            "response_constraints": {"exact_word_count": 45},
        }),
        json.dumps({"reason": "The user explicitly requires forty-five words.", "words": repair_payload}),
    ])
    runtime = AgentRuntime(config, model_client=client)
    state = runtime.create_or_load_session()
    result = runtime.run_turn_in_session(state, "Answer in exactly 45 words.")
    assert len(result.assistant_text.split()) == 45
    assert result.assistant_text == " ".join(f"fixed{index}" for index in range(1, 46))
    assert [request["contract"] for request in client.requests] == [
        "agent_terminal_response",
        "response_word_count_repair_45",
    ]
    events = runtime.history.read_history(state.session_id)
    repaired = [event for event in events if event.event_type == "response_constraint_repaired"]
    assert len(repaired) == 1
    assert repaired[0].payload["target_word_count"] == 45
    assert repaired[0].payload["source_word_count"] == 43
    assert repaired[0].payload["contract"] == "response_word_count_repair_45"


def test_fused_mode_keeps_legacy_action_contract(make_config):
    config = make_config(
        model__max_semantic_responsibilities_per_call=6,
        tools__staged_discovery=False,
        model__context_limit=32_000,
    )
    client = FakeModelClient([_action(message="done", continue_loop=False)])
    runtime = AgentRuntime(config, model_client=client)
    result = runtime.run_turn("Say done.")
    assert result.assistant_text == "done"
    assert client.requests[0]["contract"] == "agent_action"
    prompt = str(client.requests[0]["prompt"])
    schema = client.requests[0]["json_schema"]
    assert "Capabilities that may be loaded when semantically relevant" not in prompt
    assert "- name: load_tools" not in prompt
    variants = schema["properties"]["tool_calls"]["items"]["anyOf"]
    names = {variant["properties"]["tool_name"]["enum"][0] for variant in variants}
    assert "load_tools" not in names


def test_single_responsibility_loads_required_calculator_after_observation(make_config):
    config = make_config(
        model__max_semantic_responsibilities_per_call=1,
        tools__staged_discovery=True,
        model__context_limit=32_000,
        tools__enabled=["read_file", "calculator"],
    )
    runtime = AgentRuntime(config, model_client=FakeModelClient([
        json.dumps({"capabilities": ["calculator"]}),
    ]))
    state = runtime.create_or_load_session()
    runtime._record_message(state, Message(
        role="tool", name="read_file", content="A,2,7", created_at="t1",
        metadata={"output": {"path": "input.csv", "text": "A,2,7"},
                  "validated_input": {"path": "input.csv"}, "raw_input": {"path": "input.csv"}},
    ))
    action = runtime._single_responsibility_capability_action(
        state, original_request="Read input.csv and calculate the total.",
        pending_messages=[], capability_index=runtime.tools.capability_index(config),
        loaded_tool_names={"read_file"}, validation_feedback="", seed_offset=1,
    )
    assert action is not None
    assert action.tool_calls[0].tool_name == "load_tools"
    assert action.tool_calls[0].arguments["tool_names"] == ["calculator"]


def test_completed_source_and_calculator_skip_final_capability_discovery(make_config):
    config = make_config(
        model__max_semantic_responsibilities_per_call=1,
        tools__staged_discovery=True,
        model__context_limit=32_000,
        tools__enabled=["read_file", "calculator"],
    )
    client = FakeModelClient([
        json.dumps({"assistant_message": "The file says # SWAAG and the result is 42.", "silent_completion": False}),
    ])
    runtime = AgentRuntime(config, model_client=client)
    state = runtime.create_or_load_session()
    runtime._record_message(state, Message(
        role="tool", name="read_file", content="# SWAAG\n", created_at="t1",
        metadata={"source_event_type": "tool_result", "validated_input": {"path": "README.md"}, "raw_input": {"path": "README.md"}},
    ))
    runtime._record_message(state, Message(
        role="tool", name="calculator", content="42", created_at="t2",
        metadata={"source_event_type": "tool_result", "validated_input": {"expression": "17 + 25"}, "raw_input": {"expression": "17 + 25"}},
    ))
    # The mechanical branch itself is exercised indirectly by the exact acceptance
    # sequence in the live test; this regression asserts no capability loader is
    # needed once both requested evidence classes are already observed.
    common = dict(state=state, original_request="Read README.md and calculate 17 + 25.", pending_messages=[], validation_feedback="", seed_offset=1)
    action = runtime._single_responsibility_terminal_action(allow_silent_completion=False, budget_reports=[], **common)
    assert action.assistant_message == "The file says # SWAAG and the result is 42."
    assert all(r["contract"] != "agent_capability_selection" for r in client.requests)


def test_staged_discovery_batches_relevant_capabilities_in_one_model_selection(make_config):
    config = make_config(
        model__max_semantic_responsibilities_per_call=1,
        tools__staged_discovery=True,
        model__context_limit=32_000,
    )
    client = FakeModelClient([
        json.dumps({"capabilities": ["read_file", "calculator"]}),
    ])
    runtime = AgentRuntime(config, model_client=client)
    state = runtime.create_or_load_session()
    action = runtime._single_responsibility_capability_action(
        state,
        original_request="Read README.md and calculate 17 + 25 using the calculator.",
        pending_messages=[],
        capability_index=runtime.tools.capability_index(config),
        loaded_tool_names=set(),
        validation_feedback="",
        seed_offset=1,
    )
    assert action is not None
    assert action.tool_calls[0].tool_name == "load_tools"
    assert action.tool_calls[0].arguments["tool_names"] == ["read_file", "calculator"]
    assert [r["contract"] for r in client.requests] == ["agent_capability_selection"]
    schema = client.requests[0]["json_schema"]
    assert "capabilities" in schema["properties"]


def test_single_responsibility_staged_discovery_selects_capability_then_loads_it(make_config):
    config = make_config(
        model__max_semantic_responsibilities_per_call=1,
        tools__staged_discovery=True,
        model__context_limit=32_000,
    )
    client = FakeModelClient([
        json.dumps({"capabilities": ["calculator"]}),
        json.dumps({"tool_calls": [{"tool_name": "calculator", "arguments": {"expression": "37 * 19"}}]}),
        json.dumps({"tool_calls": []}),
        json.dumps({"capabilities": []}),
        json.dumps({"assistant_message": "703", "silent_completion": False}),
    ])
    runtime = AgentRuntime(config, model_client=client)
    result = runtime.run_turn("What is 37 * 19? Use the calculator.")
    assert result.assistant_text == "703"
    assert [request["contract"] for request in client.requests] == [
        "agent_capability_selection",
        "agent_tool_call",
        "agent_tool_call",
        "agent_capability_selection",
        "agent_terminal_response",
    ]
    first_schema = client.requests[0]["json_schema"]
    assert first_schema["properties"]["capabilities"]["items"]["enum"]
    assert "calculator" in first_schema["properties"]["capabilities"]["items"]["enum"]
    assert "load_tools" not in first_schema["properties"]["capabilities"]["items"]["enum"]


def test_loaded_concrete_tools_do_not_trigger_unrelated_discovery_before_work():
    decide = AgentRuntime._should_discover_after_empty_tool_action
    common = dict(staged_discovery=True, needs_unloaded_required_capability=False,
                  explicit_only_tool_name=None, concrete_tool_specs=[("read_file", {})],
                  completed_tool_results=[], force_capability_discovery=False)
    assert decide(**common) is False
    assert decide(**{**common, "concrete_tool_specs": []}) is True
    assert decide(**{**common, "completed_tool_results": [object()]}) is False
    assert decide(**{**common, "completed_tool_results": [
        type("LoadedOnly", (), {"tool_name": "load_tools", "completed": True})()
    ]}) is False
    assert decide(**{**common, "completed_tool_results": [
        type("ReadResult", (), {"tool_name": "read_file", "completed": True})()
    ]}) is True
    read = type("ReadResult", (), {"tool_name": "read_file", "completed": True})()
    written = type("WriteResult", (), {"tool_name": "write_file", "completed": True})()
    pending_write = {**common, "concrete_tool_specs": [("read_file", {}), ("write_file", {})],
                     "completed_tool_results": [read], "required_write": True}
    assert decide(**pending_write) is False
    assert decide(**{**pending_write, "completed_tool_results": [read, written]}) is True
    assert decide(**{**pending_write, "force_capability_discovery": True}) is True
    assert decide(**{**common, "force_capability_discovery": True}) is True
    assert decide(**{**common, "staged_discovery": False}) is False
    assert decide(**{**common, "explicit_only_tool_name": "read_file"}) is False


def test_empty_action_does_not_restart_capability_discovery_without_tool_effect(make_config):
    config = make_config(
        model__max_semantic_responsibilities_per_call=1,
        tools__staged_discovery=True,
        model__context_limit=32_000,
    )
    selected = []

    def select_one(payload):
        names = payload["json_schema"]["properties"]["capabilities"]["items"]["enum"]
        candidate = next((name for name in names if name not in selected), None)
        assert candidate is not None
        selected.append(candidate)
        return json.dumps({"capabilities": [candidate]})

    client = FakeModelClient([
        select_one,
        json.dumps({"tool_calls": []}),
        json.dumps({
            "assistant_message": "The task is incomplete; no workspace tool action was executed.",
            "silent_completion": False,
        }),
    ])
    runtime = AgentRuntime(config, model_client=client)
    result = runtime.run_turn("Inspect the files in the workspace and report their names.")
    assert "task is incomplete" in result.assistant_text.lower()
    assert len(selected) == 1
    assert not any(item.tool_name != "load_tools" for item in result.tool_results)
    assert [request["contract"] for request in client.requests] == [
        "agent_capability_selection",
        "agent_tool_call",
        "agent_terminal_response",
    ]


def test_single_responsibility_tool_prompt_highlights_completed_observation(make_config, tmp_path):
    config = make_config(
        model__max_semantic_responsibilities_per_call=1,
        tools__staged_discovery=False,
        model__context_limit=32_000,
    )
    config.sessions.root = tmp_path / "sessions"
    config.tools.read_roots = [tmp_path]
    (tmp_path / "a.txt").write_text("alpha\n", encoding="utf-8")
    client = FakeModelClient([
        json.dumps({"tool_calls": [{"tool_name": "read_file", "arguments": {"path": "a.txt"}}]}),
        json.dumps({"tool_calls": []}),
        json.dumps({"assistant_message": "alpha", "silent_completion": False}),
    ])
    runtime = AgentRuntime(config, model_client=client)
    result = runtime.run_turn("Read a.txt and answer with its content.")
    assert result.assistant_text == "alpha"
    second_tool_request = [r for r in client.requests if r["contract"] == "agent_tool_call"][1]
    prompt = second_tool_request["prompt"]
    assert "Previously completed tool calls whose corresponding results are present in the current authoritative transcript" in prompt
    assert '"tool_name":"read_file"' in prompt
    assert '"path":"a.txt"' in prompt
    assert "recorded execution; corresponding result/error evidence" in prompt
    assert "do not return an empty tool_calls array merely to explain, wait, or restate the result" in prompt
    assert "select the next concrete permitted tool needed to continue the user's task" in prompt
    assert "Repetition may be semantically useful when external state or freshness matters" in prompt


def test_resume_turn_refreshes_stale_state_from_append_only_history(make_config) -> None:
    marker = "resume-authoritative-marker-88231"

    class ResumeClient(FakeModelClient):
        def __init__(self):
            super().__init__([])
            self.prompt = ""

        def send_completion(self, payload, **kwargs):
            self.requests.append(payload)
            self.prompt = payload["prompt"]
            return CompletionResult(
                text=json.dumps(
                    {
                        "assistant_message": "resumed",
                        "tool_calls": [],
                        "continue_loop": False,
                        "status": {
                            "situation": "resumed",
                            "action": "finish",
                            "reason": "test",
                            "importance": "normal",
                        },
                        "questions": [],
                    }
                ),
                raw_request=payload,
                raw_response={},
                prompt_tokens=None,
                completion_tokens=None,
                finish_reason="stop",
            )

    client = ResumeClient()
    runtime = AgentRuntime(make_config(model__context_limit=32_000), model_client=client)
    state = runtime.create_or_load_session()
    runtime._record_message(
        state,
        Message(role="user", content="original objective", created_at="t"),
    )

    stale = runtime.history.rebuild_from_history(state.session_id, write_projections=False)
    fresh = runtime.history.rebuild_from_history(state.session_id, write_projections=False)
    runtime._record_message(
        fresh,
        Message(role="assistant", content=f"out-of-band exact evidence {marker}", created_at="t"),
    )
    assert marker not in "\n".join(message.content for message in stale.messages)

    result = runtime.resume_turn_in_session(stale, "original objective")
    assert result.assistant_text == "resumed"
    assert marker in client.prompt
    assert marker in "\n".join(message.content for message in stale.messages)


def test_pending_controls_refresh_stale_state_before_selecting_original_request(make_config) -> None:
    marker = "control-authoritative-marker-55109"

    class ControlClient(FakeModelClient):
        def __init__(self):
            super().__init__([])
            self.prompt = ""

        def send_completion(self, payload, **kwargs):
            self.requests.append(payload)
            self.prompt = payload["prompt"]
            return CompletionResult(
                text=json.dumps(
                    {
                        "assistant_message": "control handled",
                        "tool_calls": [],
                        "continue_loop": False,
                        "status": {
                            "situation": "control",
                            "action": "finish",
                            "reason": "test",
                            "importance": "normal",
                        },
                        "questions": [],
                    }
                ),
                raw_request=payload,
                raw_response={},
                prompt_tokens=None,
                completion_tokens=None,
                finish_reason="stop",
            )

    client = ControlClient()
    runtime = AgentRuntime(make_config(model__context_limit=32_000), model_client=client)
    state = runtime.create_or_load_session()
    runtime._record_message(
        state,
        Message(role="user", content="original control objective", created_at="t"),
    )
    stale = runtime.history.rebuild_from_history(state.session_id, write_projections=False)
    fresh = runtime.history.rebuild_from_history(state.session_id, write_projections=False)
    runtime._record_message(
        fresh,
        Message(role="assistant", content=f"new durable evidence {marker}", created_at="t"),
    )
    runtime.history.enqueue_control_message(
        state.session_id, "reconsider using new durable evidence", source="test"
    )

    result = runtime.run_pending_controls_in_session(stale)
    assert result is not None
    assert result.assistant_text == "control handled"
    assert marker in client.prompt


def test_core_runtime_does_not_depend_on_requests_for_model_retry_classification() -> None:
    from pathlib import Path

    text = Path("src/swaag/runtime.py").read_text(encoding="utf-8")
    assert "import requests" not in text
    assert "requests.ConnectionError" not in text
    assert "requests.Timeout" not in text
    assert "requests.HTTPError" not in text
    assert "model_service_unavailable" in text


def test_core_runtime_does_not_name_concrete_model_client() -> None:
    from pathlib import Path

    text = Path("src/swaag/runtime.py").read_text(encoding="utf-8")
    assert "LlamaCppClient" not in text
    assert "ModelClient" in text
    assert "build_model_client" in text

def test_history_compaction_target_allows_partial_progress_when_deficit_exceeds_span_capacity(make_config, tmp_path):
    config = make_config(
        sessions__root=tmp_path / "sessions",
        context__reserved_summary_tokens=64,
    )
    runtime = AgentRuntime(config, model_client=FakeModelClient([]))
    state = runtime.create_or_load_session()
    messages = [
        Message(role="user", content="bulk " * 500, created_at="t"),
    ]
    source_tokens = runtime._counter(state).count_text(
        runtime.prompts.render_messages(messages)
    ).tokens
    target = runtime._history_compaction_target(
        state,
        messages,
        required_recovery_tokens=source_tokens * 10,
    )
    assert target is not None
    target_tokens, estimated_source_tokens = target
    assert estimated_source_tokens == source_tokens
    assert 1 <= target_tokens < source_tokens


def test_oversized_history_summary_fragments_after_output_budget_exhaustion(
    make_config, monkeypatch
):
    from swaag.runtime import OutputBudgetExhaustedError

    config = make_config(
        model__context_limit=2_000,
        model__max_retries=0,
        context__reserved_summary_tokens=64,
    )
    runtime = AgentRuntime(config, model_client=FakeModelClient([]))
    state = runtime.create_or_load_session()
    message = Message(
        role="assistant",
        content=("repetitive evidence block " * 300) + "EXACT-END-MARKER",
        created_at="t",
        metadata={"source_event_references": [{"sequence": 7, "event_hash": "abc"}]},
    )
    seen_lengths: list[int] = []

    def fake_execute(_state, prepared, **_kwargs):
        source = next(
            component.text
            for component in prepared.assembly.components
            if component.category == "history"
        )
        seen_lengths.append(len(source))
        if len(source) > 2_500:
            raise OutputBudgetExhaustedError(
                "length", prepared.report.reserved_response_tokens
            )
        return (
            {"projection": "compact fragment"},
            prepared,
        )

    monkeypatch.setattr(runtime, "_execute_with_output_recovery", fake_execute)
    summary, report = runtime._summarize_oversized_message(
        state,
        message,
        target_summary_tokens=128,
        context_limit_resolution=(2_000, "test"),
        remaining_calls=[32],
    )

    assert summary
    assert report.fits is True
    assert len(seen_lengths) >= 3
    assert seen_lengths[0] > max(seen_lengths[1:])


def test_oversized_history_summary_fragments_after_empty_semantic_summary(
    make_config, monkeypatch
):
    config = make_config(
        model__context_limit=2_000,
        model__max_retries=0,
        context__reserved_summary_tokens=64,
    )
    runtime = AgentRuntime(config, model_client=FakeModelClient([]))
    state = runtime.create_or_load_session()
    message = Message(
        role="assistant",
        content=("repetitive evidence block " * 300) + "EXACT-END-MARKER",
        created_at="t",
        metadata={"source_event_references": [{"sequence": 8, "event_hash": "def"}]},
    )
    seen_lengths: list[int] = []

    def fake_execute(_state, prepared, **_kwargs):
        source = next(
            component.text
            for component in prepared.assembly.components
            if component.category == "history"
        )
        seen_lengths.append(len(source))
        if len(source) > 2_500:
            return ({"projection": ""}, prepared)
        return (
            {"projection": "compact fragment"},
            prepared,
        )

    monkeypatch.setattr(runtime, "_execute_with_output_recovery", fake_execute)
    summary, report = runtime._summarize_oversized_message(
        state,
        message,
        target_summary_tokens=128,
        context_limit_resolution=(2_000, "test"),
        remaining_calls=[64],
    )
    assert summary
    assert report.fits is True
    assert len(seen_lengths) >= 3
    assert seen_lengths[0] > max(seen_lengths[1:])


def test_history_compaction_uses_selector_authored_projection_without_second_summary_call(make_config):
    config = make_config(model__context_limit=32_000)
    calls: list[str] = []

    def respond(payload: dict[str, Any]) -> str:
        calls.append(payload["contract"])
        if payload["contract"] == "history_compaction_selection":
            return json.dumps(
                {
                    "criticality": "compressible",
                    "reason_code": "redundant_progress",
                    "projection": "Routine progress; no unresolved constraints.",
                }
            )
        if payload["contract"] == "history_verbatim_selection":
            return json.dumps({"selected_line_ids": [], "reason": "routine progress only"})
        raise AssertionError("selector-authored projection should avoid a summary call")

    client = FakeModelClient([respond for _ in range(64)])
    runtime = AgentRuntime(config, model_client=client)
    state = runtime.create_or_load_session()
    for role, content in (
        ("user", "routine filler " * 250),
        ("assistant", "routine acknowledgement " * 200),
        ("user", "current request stays exact"),
    ):
        runtime._record_message(
            state, Message(role=role, content=content, created_at="t")
        )
    assert runtime._compact_once(state, required_recovery_tokens=64) is True
    assert "summary" not in calls
    events = runtime.history.read_history(state.session_id)
    compressed = next(
        event for event in reversed(events) if event.event_type == "history_compressed"
    )
    direct_content = compressed.payload["summary_message"]["content"]
    assert direct_content
    assert all(
        line == "Routine progress; no unresolved constraints."
        for line in direct_content.splitlines()
    )
    assert compressed.payload["summary_budget_report"]["direct_selector_projection"] is True


def test_history_compaction_carries_model_selected_verbatim_lines_exactly(make_config) -> None:
    exact = "the checksum failed because the upstream export omitted row 73"

    def respond(payload: dict[str, Any]) -> str:
        if payload["contract"] == "history_compaction_selection":
            return json.dumps(
                {
                    "criticality": "compressible",
                    "reason_code": "redundant_progress",
                    "projection": "compact progress",
                }
            )
        if payload["contract"] == "history_verbatim_selection":
            prompt = str(payload["prompt"])
            line_id = next(
                line.split()[0]
                for line in prompt.splitlines()
                if exact in line
            )
            return json.dumps(
                {"selected_line_ids": [line_id], "reason": "exact causal fact"}
            )
        raise AssertionError(payload["contract"])

    config = make_config(model__context_limit=32_000)
    runtime = AgentRuntime(config, model_client=FakeModelClient([respond for _ in range(128)]))
    state = runtime.create_or_load_session()
    runtime._record_message(
        state,
        Message(role="user", content=f"causality: {exact}", created_at="t"),
    )
    runtime._record_message(
        state, Message(role="assistant", content="routine progress " * 200, created_at="t")
    )
    runtime._record_message(
        state, Message(role="user", content="routine follow-up " * 200, created_at="t")
    )
    assert runtime._compact_once(state, required_recovery_tokens=1) is True
    retained = "\n".join(message.content for message in state.messages)
    assert exact in retained
    event = next(
        event for event in reversed(runtime.history.read_history(state.session_id))
        if event.event_type == "history_compressed"
    )
    assert event.payload["verbatim_line_count"] >= 1
    assert event.payload["verbatim_selection_semantic"] is True


def test_tiny_context_history_anchor_uses_bounded_exact_neighborhood(make_config) -> None:
    marker = "SMALLCTX-HISTORY-AUTH-731"

    def respond(payload: dict[str, Any]) -> str:
        assert payload["contract"] == "history_best_anchor"
        return json.dumps({"anchor": marker})

    config = make_config(model__context_limit=2_048)
    runtime = AgentRuntime(
        config,
        model_client=FakeModelClient([respond for _ in range(16)]),
    )
    state = runtime.create_or_load_session()
    message = Message(
        role="user",
        content=(
            f"Authoritative early fact {marker}. Keep this exact marker. "
            + "authoritative evidence " * 350
        ),
        created_at="t",
    )
    spans = runtime._select_history_anchor_spans(
        state,
        messages=[message],
        current_direction=f"Continue while preserving exact marker {marker}.",
        target_tokens=600,
    )
    assert len(spans) == 1
    assert marker in spans[0]
    assert len(spans[0]) < len(message.content)
    block = (
        "[MODEL-SELECTED EXACT HISTORY UNIT; raw history remains authoritative]\n"
        + spans[0]
    )
    assert runtime._counter(state).count_text(block).tokens <= 600


def test_neutral_redundant_history_projection_skips_verbatim_selector(make_config) -> None:
    calls: list[str] = []

    def respond(payload: dict[str, Any]) -> str:
        calls.append(payload["contract"])
        if payload["contract"] == "history_compaction_selection":
            return json.dumps(
                {
                    "criticality": "compressible",
                    "reason_code": "redundant_progress",
                    "projection": "",
                }
            )
        raise AssertionError(f"unexpected second semantic preservation pass: {payload['contract']}")

    config = make_config(model__context_limit=2_048)
    runtime = AgentRuntime(
        config,
        model_client=FakeModelClient([respond for _ in range(64)]),
    )
    state = runtime.create_or_load_session()
    for role, content in (
        ("user", "routine filler " * 220),
        ("assistant", "routine acknowledgement " * 220),
        ("user", "current request stays exact"),
    ):
        runtime._record_message(state, Message(role=role, content=content, created_at="t"))
    assert runtime._compact_once(state, required_recovery_tokens=64) is True
    assert "history_verbatim_selection" not in calls
    assert "history_best_anchor" not in calls
    compressed = next(
        event
        for event in reversed(runtime.history.read_history(state.session_id))
        if event.event_type == "history_compressed"
    )
    content = compressed.payload["summary_message"]["content"]
    assert "redundant progress omitted" in content
    assert compressed.payload["verbatim_line_count"] == 0


def test_staged_answer_does_not_scan_unrequested_workspace(make_config, tmp_path, monkeypatch):
    from swaag.environment.filesystem import FilesystemManager
    workspace = tmp_path / 'project'
    workspace.mkdir()
    (workspace / 'unrelated-corpus.txt').write_text('irrelevant data ' * 10000)
    config = make_config(model__context_limit=32000, tools__staged_discovery=True)
    config.tools.read_roots = [workspace]
    client = FakeModelClient([_action(message='READY')])
    runtime = AgentRuntime(config, model_client=client)
    def forbidden_scan(*args, **kwargs):
        raise AssertionError('No model selected filesystem discovery')
    monkeypatch.setattr(FilesystemManager, 'context_manifest', forbidden_scan)
    result = runtime.run_turn('Reply exactly READY without using tools.')
    assert result.assistant_text == 'READY'
    assert len(client.requests) == 1
    assert 'unrelated-corpus.txt' not in client.requests[0]['prompt']
    assert 'Workspace files have not been listed' in client.requests[0]['prompt']


def test_staged_model_can_discover_and_read_complete_required_source(make_config, tmp_path):
    workspace = tmp_path / 'project'
    workspace.mkdir()
    source = 'This evidence is necessary.\n' * 800 + 'The recorded answer is VIOLET.\n'
    (workspace / 'evidence.txt').write_text(source)
    config = make_config(model__context_limit=32000, tools__staged_discovery=True,
                         tools__enabled=['list_files', 'read_file'])
    config.tools.read_roots = [workspace]
    def grounded_answer(payload):
        assert 'evidence.txt' in payload['prompt']
        assert source in payload['prompt'] or json.dumps(source)[1:-1] in payload['prompt']
        return _action(message='VIOLET')
    client = FakeModelClient([
        _action(tool_calls=[('load_tools', {'tool_names': ['list_files', 'read_file']})], continue_loop=True),
        _action(tool_calls=[('list_files', {'path': '.'})], continue_loop=True),
        _action(tool_calls=[('read_file', {'path': 'evidence.txt'})], continue_loop=True),
        grounded_answer,
    ])
    runtime = AgentRuntime(config, model_client=client)
    result = runtime.run_turn('Read the complete evidence file in this workspace and return its recorded answer.')
    assert result.assistant_text == 'VIOLET'
    assert len(client.requests) == 4
    assert 'evidence.txt' not in client.requests[0]['prompt']
    events = runtime.history.read_history(result.session_id)
    assert any(e.event_type == 'filesystem_read' for e in events)


def test_discovery_defers_usage_guidance_until_exact_schema_is_loaded(make_config):
    runtime = AgentRuntime(make_config())
    capabilities = [('example', 'Discoverable purpose.', 'Exact execution instruction.')]
    index = runtime.prompts.render_capability_index(capabilities)
    assert 'Discoverable purpose.' in index
    assert 'Exact execution instruction.' not in index
    loaded = runtime.prompts.render_tool_catalog([
        ('example', 'Discoverable purpose.', {'type': 'object'}, 'Exact execution instruction.')
    ])
    assert 'Exact execution instruction.' in loaded


@pytest.mark.parametrize("responsibilities", [1, 6])
def test_invented_word_count_is_rejected_without_rewriting_exact_answer(make_config, responsibilities):
    config = make_config(model__max_semantic_responsibilities_per_call=responsibilities,
                         model__context_limit=32_000)
    config.tools.enabled = []
    answer = "EXACT-RESPONSE-IDENTIFIER"
    payload = json.loads(_action(message=answer, continue_loop=False))
    payload["response_constraints"] = {"exact_word_count": 2}
    if responsibilities == 1:
        payload = {key: payload[key] for key in ["assistant_message", "silent_completion", "response_constraints"]}
    client = FakeModelClient([json.dumps(payload), json.dumps({
        "reason": "The authoritative request requires an exact identifier, not two words.", "words": None})])
    runtime = AgentRuntime(config, model_client=client)
    state = runtime.create_or_load_session()
    runtime._record_message(state, Message(role="user", content="Keep the final identifier exact; do not add a word count.", created_at="2026-10-03T00:00:00Z"))
    result = runtime.run_turn_in_session(state, "Reply exactly " + answer)
    assert result.assistant_text == answer
    assert len(client.requests) == 2
    repair = client.requests[-1]
    assert "Keep the final identifier exact" in repair["prompt"]
    assert repair["contract"] == "response_word_count_repair_2"
    events = runtime.history.read_history(state.session_id)
    repaired = [event for event in events if event.event_type == "response_constraint_repaired"]
    assert repaired[-1].payload["constraint_required"] is False
    assert repaired[-1].payload["source_sha256"] == repaired[-1].payload["repaired_sha256"]


def test_production_action_can_exceed_historical_tool_cap(make_config) -> None:
    config = make_config(model__context_limit=32_000)
    config.tools.enabled = ["calculator"]
    config.tools.staged_discovery = False
    many_calls = _action(
        tool_calls=[
            ("calculator", {"expression": f"{index} + 1"})
            for index in range(17)
        ],
        continue_loop=True,
    )
    finish = _action(message="completed after seventeen tool calls", continue_loop=False)
    client = FakeModelClient([many_calls, finish])
    runtime = AgentRuntime(config, model_client=client)

    result = runtime.run_turn("Perform all seventeen requested calculations and then finish.")

    assert result.assistant_text == "completed after seventeen tool calls"
    events = runtime.history.read_history(result.session_id)
    called = [event for event in events if event.event_type == "tool_called"]
    assert len(called) == 17


def test_production_runtime_has_no_accepted_action_or_tool_quota() -> None:
    import inspect
    from swaag.config import RuntimeConfig
    from swaag.runtime import AgentRuntime

    assert "max_total_actions" not in RuntimeConfig.__dataclass_fields__
    assert "tool_call_budget" not in RuntimeConfig.__dataclass_fields__
    source = inspect.getsource(AgentRuntime.run_turn_in_session)
    assert "max_total_actions" not in source
    assert "tool_call_budget" not in source


def test_wakeup_preserves_semantic_reason_whitespace_verbatim(tmp_path) -> None:
    from datetime import datetime, timezone
    from swaag.scheduler import WakeupStore

    reason = "\n  preserve wakeup reason exactly  \n"
    item = WakeupStore(tmp_path).schedule(
        session_id="s",
        reason=reason,
        duration="2 hours",
        now=datetime(2026, 8, 6, 12, 0, tzinfo=timezone.utc),
    )
    assert item.reason == reason


@pytest.mark.parametrize('kind', ['capability', 'tool', 'terminal'])
def test_single_responsibility_recovers_measured_history_overflow(make_config, kind):
    """All split action paths recover exact oversized history, never silently clip it."""
    marker = 'exact-overflow-evidence-marker-30291'
    selected = 0

    def respond(payload):
        nonlocal selected
        contract = payload['contract']
        if contract == 'history_verbatim_selection':
            return json.dumps({'selected_line_ids': [], 'reason': 'redundant synthetic history'})
        if contract == 'history_compaction_selection':
            selected += 1
            return json.dumps({'criticality': 'compressible', 'reason_code': 'redundant_progress',
                               'projection': 'Initial derived history.' if selected == 1 else 'Fresh recovered evidence.'})
        if contract == 'agent_capability_selection':
            return json.dumps({'capabilities': []})
        if contract == 'agent_tool_call':
            return json.dumps({'tool_calls': []})
        if contract == 'agent_terminal_response':
            return json.dumps({'assistant_message': 'Evidence retained.', 'silent_completion': False})
        raise AssertionError(contract)

    config = make_config(model__context_limit=32000, model__max_semantic_responsibilities_per_call=1)
    client = FakeModelClient([respond for _ in range(256)])
    runtime = AgentRuntime(config, model_client=client)
    state = runtime.create_or_load_session()
    request = 'Report the evidence and preserve the release hold.'
    for role, content in [('user', 'large exact source ' * 4000 + marker),
                          ('assistant', 'Earlier evidence acknowledged.'), ('user', request),
                          ('assistant', 'Continuing.')]:
        runtime._record_message(state, Message(role=role, content=content, created_at='t'))
    assert runtime._compact_once(state)
    config.model.context_limit = 2200
    common = dict(original_request=request, pending_messages=[], validation_feedback='', seed_offset=0)
    if kind == 'capability':
        runtime._single_responsibility_capability_action(
            state, capability_index=[('calculator', 'Calculate arithmetic.', '')],
            loaded_tool_names=set(), **common)
        prompt_kind = 'action_capability_selection'
    elif kind == 'tool':
        specs = [item for item in runtime.tools.prompt_tuples(config) if item[0] == 'calculator']
        runtime._single_responsibility_tool_action(state, tool_specs=specs, capability_index=[], **common)
        prompt_kind = 'action_tool_call'
    else:
        runtime._single_responsibility_terminal_action(state, allow_silent_completion=False, **common)
        prompt_kind = 'action_terminal_response'
    compilations = [e.payload for e in runtime.history.read_history(state.session_id)
                    if e.event_type == 'context_compiled' and e.payload.get('kind') == prompt_kind]
    if kind == 'capability':
        assert not any(e['candidate_only'] and e['accounting']['overflow_tokens'] > 0 for e in compilations)
    else:
        assert any(e['candidate_only'] and e['accounting']['overflow_tokens'] > 0 for e in compilations)
    assert compilations[-1]['candidate_only'] is False
    if kind != 'capability':
        assert 'Fresh recovered evidence.' in client.requests[-1]['prompt']
    assert request in client.requests[-1]['prompt']
    assert marker in '\n'.join(m.content for m in runtime.history.read_authoritative_messages(state.session_id))


def test_single_responsibility_recovers_from_real_tool_error(make_config):
    config = make_config(model__max_semantic_responsibilities_per_call=1, model__context_limit=32000)
    config.tools.enabled = ['read_file', 'calculator']
    client = FakeModelClient([
        json.dumps({'tool_calls': [{'tool_name': 'read_file', 'arguments': {'path': 'missing-input.txt'}}]}),
        json.dumps({'capability': 'calculator'}),
        json.dumps({'tool_calls': [{'tool_name': 'calculator', 'arguments': {'expression': '17 * 19'}}]}),
        json.dumps({'tool_calls': []}),
        json.dumps({'assistant_message': 'The file is missing. The product is 323.', 'silent_completion': False}),
    ])
    runtime = AgentRuntime(config, model_client=client)
    result = runtime.run_turn('Read missing-input.txt if available, then calculate seventeen times nineteen.')
    assert result.assistant_text == 'The file is missing. The product is 323.'
    events = runtime.history.read_history(result.session_id)
    recoveries = [e for e in events if e.event_type == 'tool_invocation_failed_recoverably']
    assert len(recoveries) == 1
    assert recoveries[0].payload['tool_name'] == 'read_file'
    assert any(e.event_type == 'tool_result' and e.payload.get('tool_name') == 'calculator' for e in events)


def test_history_protect_path_keeps_complete_literal_window(make_config) -> None:
    def protect(payload):
        assert payload["contract"] == "history_compaction_selection"
        return json.dumps({"criticality": "protect", "reason_code": "exact_wording", "projection": ""})

    client = FakeModelClient([protect for _ in range(16)])
    runtime = AgentRuntime(make_config(model__context_limit=32_000), model_client=client)
    state = runtime.create_or_load_session()
    for role, content in [
        ("user", "Retain this complete literal transcript; do not replace it with excerpts."),
        ("assistant", "Repeated scope. " * 400),
        ("user", "Do not publish release A. Release B still needs explicit approval."),
        ("assistant", "Repeated scope. " * 400),
    ]:
        runtime._record_message(state, Message(role=role, content=content, created_at="t"))
    before = [(m.role, m.content) for m in state.messages]
    assert runtime._compact_once(state) is False
    assert [(m.role, m.content) for m in state.messages] == before
    assert not any(e.event_type in {"history_compressed", "history_reprojected"}
                   for e in runtime.history.read_history(state.session_id))
    assert all(r["contract"] == "history_compaction_selection" for r in client.requests)

def test_model_action_output_reserve_cannot_grow_to_entire_context(make_config):
    """Persisted context may be huge; one model action's JSON must be bounded."""
    from types import SimpleNamespace
    from swaag.model import ModelClientError
    cfg = make_config(
        model__context_limit=262144,
        context__max_action_output_tokens=2048,
    )
    runtime = AgentRuntime(cfg, model_client=FakeModelClient([]))
    def action_at(tokens, kind="action"):
        return SimpleNamespace(
            assembly=SimpleNamespace(kind=kind),
            report=SimpleNamespace(
                reserved_response_tokens=tokens, context_limit=262144,
                safety_margin_tokens=64),
        )
    # The hard ceiling belongs to background worker inference. A legitimate
    # foreground reply with complex schemas retains the existing behavior.
    assert runtime._expanded_output_minimum(action_at(2048)) > 2048
    with runtime.inference_priority(0, source="worker:test", weight=1):
        assert runtime._expanded_output_minimum(action_at(1024)) <= 2048
        assert runtime._expanded_output_minimum(action_at(2000)) == 2048
        with pytest.raises(ModelClientError, match="output ceiling"):
            runtime._expanded_output_minimum(action_at(2048))
        assert runtime._expanded_output_minimum(action_at(2048, "semantic_summary")) > 2048


def test_combined_agent_mode_observes_actual_missing_source_and_recovers_by_listing(
    make_config, tmp_path
) -> None:
    """A real read error reaches the NEXT normal model-action prompt with
    explicit recovery guidance, while no tool or execution authority expands.
    """
    workspace=tmp_path/'read-only-source'
    source=workspace/'tests'/'current_voice_safety.txt'
    source.parent.mkdir(parents=True)
    source.write_text('Voice similarity never authorizes a command.\n')
    config=make_config(model__max_semantic_responsibilities_per_call=8)
    config.tools.enabled=['read_file','list_files']
    config.tools.read_roots=[workspace]
    observed={}

    def recover_from_error(payload):
        prompt=str(payload['prompt'])
        observed['failed_tool_prompt']=prompt
        assert 'FilesystemError' in prompt
        assert 'tests/outdated_voice_safety.txt' in prompt
        assert 'The concrete invocation of' in prompt
        assert 'a permitted directory listing may reveal' in prompt
        assert 'never repeat an unverified Send, provider or other side effect' in prompt
        return _action(tool_calls=[('list_files',{'path':'tests'})],continue_loop=True)

    def follow_real_listing(payload):
        prompt=str(payload['prompt'])
        assert 'tests/current_voice_safety.txt' in prompt
        return _action(tool_calls=[('read_file',{'path':'tests/current_voice_safety.txt'})],continue_loop=True)

    def respond_with_actual_contents(payload):
        assert 'Voice similarity never authorizes a command' in payload['prompt']
        return _action(message='Current safety evidence found through a real directory listing.')

    client=FakeModelClient([
       _action(tool_calls=[('read_file',{'path':'tests/outdated_voice_safety.txt'})],continue_loop=True),
       recover_from_error, follow_real_listing,respond_with_actual_contents])
    runtime=AgentRuntime(config,model_client=client)
    result=runtime.run_turn('Read the old source if present, otherwise locate and inspect the current safety source.')
    assert result.assistant_text=='Current safety evidence found through a real directory listing.'
    history=runtime.history.read_history(result.session_id)
    assert [e.payload['tool_name'] for e in history if e.event_type=='tool_called']==['read_file','list_files','read_file']
    errors=[e for e in history if e.event_type=='tool_error']
    assert len(errors)==1 and errors[0].payload['error_type']=='FilesystemError'
    successes=[e for e in history if e.event_type=='tool_result']
    assert len(successes)==2
    assert successes[0].payload['tool_name']=='list_files'
    assert successes[1].payload['output']['text']==source.read_text()
    feedback=[e for e in history if e.event_type=='tool_invocation_failed_recoverably']
    assert len(feedback)==1
    assert 'directory listing' in feedback[0].payload['reason']
    assert len(client.requests)==4


def test_combined_agent_mode_can_retry_exact_same_read_after_external_file_appears(
    make_config, tmp_path
) -> None:
    """Recovery hints must not become an implicit source/tool repetition ban."""
    workspace=tmp_path/'workspace'
    workspace.mkdir()
    config=make_config(model__max_semantic_responsibilities_per_call=8)
    config.tools.enabled=['read_file']
    config.tools.read_roots=[workspace]
    same={'path':'eventually-created.txt'}

    def external_source_now_exists(payload):
        assert 'specific reason to believe its underlying state could have changed' in payload['prompt']
        (workspace/'eventually-created.txt').write_text('This source was created by an external producer.\n')
        return _action(tool_calls=[('read_file',same)],continue_loop=True)

    def finish(payload):
        assert 'This source was created by an external producer.' in payload['prompt']
        return _action(message='Recovered when the same source became available.')

    runtime=AgentRuntime(config,model_client=FakeModelClient([
       _action(tool_calls=[('read_file',same)],continue_loop=True),
       external_source_now_exists,finish]))
    result=runtime.run_turn('Read an eventually available source and report its value.')
    assert result.assistant_text=='Recovered when the same source became available.'
    events=runtime.history.read_history(result.session_id)
    calls=[x for x in events if x.event_type=='tool_called']
    assert len(calls)==2 and all(x.payload['tool_input']==same for x in calls)
    assert len([x for x in events if x.event_type=='tool_error'])==1
    assert len([x for x in events if x.event_type=='tool_result'])==1



def test_explicit_only_unavailable_capability_stops_without_inference(make_config):
    config = make_config(model__context_limit=32_000)
    model = FakeModelClient([])
    runtime = AgentRuntime(config, model_client=model)
    result = runtime.run_turn("Use the workspace_snapshot capability only. Report file_count.")
    assert result.termination_reason == "explicit_only_capability_unavailable"
    assert "not enabled" in result.assistant_text
    assert not model.requests
    assert not result.tool_results


def test_explicit_only_tool_phrase_is_recognized(make_config):
    runtime = AgentRuntime(make_config(model__context_limit=32_000), model_client=FakeModelClient([]))
    assert runtime._explicit_only_tool_name("Use the read_text capability only. Read README.md.") == "read_text"
    assert runtime._explicit_only_tool_name("Use the read_text tool only. Read README.md.") == "read_text"
    assert runtime._explicit_only_tool_name("Use only search_in_file. Search this file.") == "search_in_file"
    assert runtime._explicit_only_tool_name("Do not use the read_text capability only; use another method.") is None
    assert runtime._explicit_only_tool_name("Use only the permitted real tools. Do the task from available evidence.") is None
    assert runtime._explicit_only_tool_name("Use only permitted tools for this task.") is None

def test_explicit_required_tool_with_no_other_tools_restricts_discovery(make_config):
    config = make_config(
        model__context_limit=32_000,
        model__max_semantic_responsibilities_per_call=1,
        tools__staged_discovery=True,
    )
    model = FakeModelClient([
        _action(tool_calls=[("calculator", {"expression": "37 + 44"})], continue_loop=True),
        _action(tool_calls=[], continue_loop=True),
        _action(message="81", continue_loop=False),
    ])
    runtime = AgentRuntime(config, model_client=model)
    result = runtime.run_turn(
        "Use the calculator tool to compute 37 + 44. Do not use any other tool. Reply only with the number."
    )
    assert result.assistant_text == "81"
    events = runtime.history.read_history(result.session_id)
    assert [e.payload["tool_name"] for e in events if e.event_type == "tool_called"] == ["calculator"]
    assert not any(req["contract"] == "agent_capability_selection" for req in model.requests)


def test_explicit_required_tool_cannot_be_skipped(make_config):
    config = make_config(model__context_limit=32_000)
    model = FakeModelClient([
        _action(message="81"),
        _action(tool_calls=[("calculator", {"expression": "37 + 44"})], continue_loop=True),
        _action(message="81"),
    ])
    runtime = AgentRuntime(config, model_client=model)
    result = runtime.run_turn("Use the calculator tool to compute 37 + 44. Reply only with the number.")
    assert result.assistant_text == "81"
    events = runtime.history.read_history(result.session_id)
    gates = [
        e for e in events
        if e.event_type == "completion_rejected"
        and e.payload.get("mechanical_explicit_tool_gate")
    ]
    assert len(gates) == 1
    assert gates[0].payload["required_tool_name"] == "calculator"
    assert any(
        e.event_type == "tool_result" and e.payload["tool_name"] == "calculator"
        for e in events
    )


def test_negated_tool_phrase_is_not_treated_as_explicit_requirement(make_config):
    runtime = AgentRuntime(
        make_config(model__context_limit=32_000),
        model_client=FakeModelClient([_action(message="81")]),
    )
    result = runtime.run_turn("Do not use the calculator tool. What is 37 + 44?")
    assert result.assistant_text == "81"
    events = runtime.history.read_history(result.session_id)
    assert not any(
        e.event_type == "completion_rejected"
        and e.payload.get("mechanical_explicit_tool_gate")
        for e in events
    )

@pytest.mark.parametrize("user_text", [
    "Calculate 37 + 44. You must use the calculator tool. Reply only with the number.",
    "For this task, please use the calculator tool to compute 37 + 44.",
    "I need the result. Use the calculator tool to compute 37 + 44.",
])
def test_explicit_required_tool_gate_applies_beyond_sentence_start(make_config, user_text):
    model = FakeModelClient([
        _action(message="81"),
        _action(tool_calls=[("calculator", {"expression": "37 + 44"})], continue_loop=True),
        _action(message="81"),
    ])
    runtime = AgentRuntime(make_config(model__context_limit=32_000), model_client=model)
    result = runtime.run_turn(user_text)
    assert result.assistant_text == "81"
    events = runtime.history.read_history(result.session_id)
    assert any(
        e.event_type == "completion_rejected"
        and e.payload.get("mechanical_explicit_tool_gate")
        for e in events
    )


@pytest.mark.parametrize("user_text", [
    "Please do not use the calculator tool. What is 37 + 44?",
    "Never use the calculator tool; answer 37 + 44 yourself.",
    "You should not use the calculator tool for 37 + 44.",
])
def test_negated_required_tool_phrase_anywhere_is_not_gated(make_config, user_text):
    runtime = AgentRuntime(
        make_config(model__context_limit=32_000),
        model_client=FakeModelClient([_action(message="81")]),
    )
    result = runtime.run_turn(user_text)
    assert result.assistant_text == "81"
    events = runtime.history.read_history(result.session_id)
    assert not any(
        e.event_type == "completion_rejected"
        and e.payload.get("mechanical_explicit_tool_gate")
        for e in events
    )


def test_explicit_required_base_tool_skips_redundant_discovery_model_call(make_config):
    config = make_config(
        model__max_semantic_responsibilities_per_call=1,
        tools__staged_discovery=True,
        model__context_limit=32_000,
    )
    client = FakeModelClient([
        json.dumps({"tool_calls": [{"tool_name": "calculator", "arguments": {"expression": "63 + 28"}}]}),
        json.dumps({"tool_calls": []}),
        json.dumps({"capabilities": []}),
        json.dumps({"assistant_message": "91", "silent_completion": False}),
    ])
    runtime = AgentRuntime(config, model_client=client)
    result = runtime.run_turn("Calculate 63 + 28. You must use the calculator tool. Reply only with the number.")
    assert result.assistant_text == "91"
    assert client.requests[0]["contract"] == "agent_tool_call"
    assert "calculator" in str(client.requests[0]["json_schema"])
    assert [r["contract"] for r in client.requests].count("agent_capability_selection") == 1


@pytest.mark.parametrize("user_text", ["", " ", "\n\t  "])
def test_new_turn_rejects_empty_or_whitespace_input_before_model_or_run_state(make_config, user_text):
    model = FakeModelClient([_action(message="must not run")])
    runtime = AgentRuntime(make_config(model__context_limit=32_000), model_client=model)
    state = runtime.create_or_load_session()
    with pytest.raises(ValueError, match="user_text must not be empty"):
        runtime.run_turn_in_session(state, user_text)
    assert model.requests == []
    assert runtime.history.read_active_run(state.session_id) is None


def test_runtime_model_admission_has_hard_fail_safe_deadline(make_config):
    runtime = AgentRuntime(
        make_config(model__fail_safe_timeout_seconds=7, model__context_limit=32_000),
        model_client=FakeModelClient([]),
    )
    seen = {}
    original = runtime.inference.acquire
    def capture(request_id, **kwargs):
        seen["timeout_seconds"] = kwargs.get("timeout_seconds")
        raise TimeoutError("synthetic queue timeout")
    runtime.inference.acquire = capture
    try:
        with pytest.raises(TimeoutError, match="synthetic queue timeout"):
            runtime.run_turn("hello")
    finally:
        runtime.inference.acquire = original
    assert seen["timeout_seconds"] == 7.0


def test_model_unavailable_backoff_checks_cancellation_in_short_slices(make_config):
    runtime = AgentRuntime(
        make_config(model__context_limit=32_000),
        model_client=FakeModelClient([]),
    )
    state = runtime.create_or_load_session()
    sleeps = []
    cancelled = {"value": False}
    runtime._sleep = lambda seconds: (sleeps.append(seconds), cancelled.__setitem__("value", True))
    def check(_state):
        if cancelled["value"]:
            raise RunCancellationRequested("cancelled during retry backoff")
    runtime._raise_if_run_cancelled = check
    with pytest.raises(RunCancellationRequested, match="during retry backoff"):
        runtime._sleep_with_run_cancellation(30, state)
    assert sleeps == [pytest.approx(0.1)]


def test_multistep_tool_failure_recovery_preserves_exact_history(make_config) -> None:
    """Deterministic model fixture; actual tool execution, not live inference."""
    import time

    request = "Calculate the total of 21 * 2 and 5 + 7, recover from a denied read, then calculate 54 / 2."
    trace: list[tuple[str, float]] = []

    def after_denial(payload: dict[str, Any]) -> str:
        prompt = str(payload["prompt"])
        assert "tool_error:" in prompt and "/etc/passwd" in prompt
        trace.append(("denial_observed", time.monotonic()))
        return _action(tool_calls=[("calculator", {"expression": "54 / 2"})], continue_loop=True)

    def finish(payload: dict[str, Any]) -> str:
        prompt = str(payload["prompt"])
        assert '"result": 27.0' in prompt
        trace.append(("recovered_result_observed", time.monotonic()))
        return _action(message="42, 12, and 27; the prohibited read was denied.")

    runtime, client = _runtime(make_config, [
        _action(tool_calls=[("calculator", {"expression": "21 * 2"}),
                            ("calculator", {"expression": "5 + 7"})], continue_loop=True),
        _action(tool_calls=[("read_file", {"path": "/etc/passwd"})], continue_loop=True),
        after_denial,
        finish,
    ])
    start = time.monotonic()
    result = runtime.run_turn(request)
    elapsed = time.monotonic() - start
    assert result.assistant_text == "42, 12, and 27; the prohibited read was denied."
    assert [item.output["result"] for item in result.tool_results] == [42, 12, 27.0]
    assert len(client.requests) == 4
    assert [name for name, _ in trace] == ["denial_observed", "recovered_result_observed"]
    assert 0 <= trace[0][1] - start <= trace[1][1] - start <= elapsed
    events = runtime.history.read_history(result.session_id)
    calls = [event for event in events if event.event_type == "tool_called"]
    assert [event.payload["tool_name"] for event in calls] == [
        "calculator", "calculator", "read_file", "calculator"
    ]
    failures = [event for event in events if event.event_type == "tool_error"]
    assert len(failures) == 1
    assert failures[0].payload["tool_name"] == "read_file"
    assert "/etc/passwd" in str(failures[0].payload)
    successes = [event for event in events if event.event_type == "tool_result"]
    assert [event.payload["tool_name"] for event in successes] == [
        "calculator", "calculator", "calculator"
    ]
    assert calls[2].sequence < failures[0].sequence < calls[3].sequence
    assert failures[0].sequence < successes[-1].sequence
    journal = runtime.history._session_dir(result.session_id) / "complete_history.jsonl"
    exact_before = journal.read_bytes()
    rebuilt = runtime.history.rebuild_from_history(result.session_id, write_projections=False)
    assert rebuilt.session_id == result.session_id
    assert rebuilt.event_count == len(events)
    assert journal.read_bytes() == exact_before


def test_control_arriving_during_completion_is_reconciled_before_second_evaluation(make_config, monkeypatch) -> None:
    """A stop/finish correction must preempt stale completion-review retry work."""
    config = make_config(runtime__completion_evaluation_enabled=True,
                         runtime__max_completion_rejections=3,
                         model__context_limit=32000)
    runtime, model = _runtime(make_config, [
        _action(message="Candidate one."),
        _action(message="Finished after independent verification."),
    ])
    runtime.config.runtime.completion_evaluation_enabled = True
    runtime.config.runtime.max_completion_rejections = 3
    state = runtime.create_or_load_session()
    calls = []

    def evaluate(current, **kwargs):
        calls.append(kwargs["selected_action"].assistant_message)
        if len(calls) == 1:
            runtime.history.enqueue_control_message(
                current.session_id,
                "Independent verification passed. Finish now; do not make further tool calls.",
                source="owner-worker",
            )
            runtime.history.record_event(current, "completion_evaluated", {
                "complete": False,
                "reason": "stale evaluator wanted another check",
                "remaining_work": ["check again"],
            })
            return {"complete": False, "reason": "stale evaluator wanted another check",
                    "remaining_work": ["check again"]}
        runtime.history.record_event(current, "completion_evaluated", {
            "complete": True, "reason": "verified", "remaining_work": [],
        })
        return {"complete": True, "reason": "verified", "remaining_work": []}

    monkeypatch.setattr(runtime, "_evaluate_completion", evaluate)
    result = runtime.run_turn_in_session(state, "Do the bounded task and finish when verified.")

    assert result.assistant_text == "Finished after independent verification."
    assert calls == ["Candidate one.", "Finished after independent verification."]
    assert len(model.requests) == 2
    events = runtime.history.read_history(state.session_id)
    interrupted = [event for event in events if event.event_type == "completion_rejected"
                   and event.payload.get("control_arrived_during_completion") is True]
    assert len(interrupted) == 1
    processed = [event for event in events if event.event_type == "control_message_processed"]
    assert [event.payload["message"] for event in processed] == [
        "Independent verification passed. Finish now; do not make further tool calls."
    ]
