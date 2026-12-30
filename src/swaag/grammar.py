from __future__ import annotations

from copy import deepcopy
from typing import Any, Iterable

from swaag.schema_portability import assert_portable_json_schema
from swaag.types import ContractSpec


def _string() -> dict[str, Any]:
    return {"type": "string"}


def _boolean() -> dict[str, Any]:
    return {"type": "boolean"}


def _array(item_schema: dict[str, Any]) -> dict[str, Any]:
    return {"type": "array", "items": item_schema}


def _closed_object(properties: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def _contract(name: str, schema: dict[str, Any]) -> ContractSpec:
    assert_portable_json_schema(schema, schema_name=name)
    return ContractSpec(name=name, mode="json_schema", json_schema=schema)


def exact_word_sequence_contract(word_count: int) -> ContractSpec:
    count = int(word_count)
    if count <= 0:
        raise ValueError("word_count must be positive")
    width = max(3, len(str(count)))
    properties = {
        f"word_{index:0{width}d}": _string()
        for index in range(1, count + 1)
    }
    return _contract(
        f"exact_word_sequence_{count}",
        _closed_object(properties),
    )



def response_word_count_repair_contract(word_count: int) -> ContractSpec:
    """Permit rejecting a model-invented constraint before enforcing its shape."""
    sequence = exact_word_sequence_contract(word_count)
    return _contract(
        f"response_word_count_repair_{word_count}",
        _closed_object({
            "reason": _string(),
            "words": {"anyOf": [sequence.json_schema, {"type": "null"}]},
        }),
    )


def yes_no_contract() -> ContractSpec:
    return _contract(
        "yes_no",
        _closed_object({"answer": {"type": "string", "enum": ["yes", "no"]}}),
    )


def summary_contract() -> ContractSpec:
    return _contract(
        "summary",
        _closed_object(
            {
                "summary": _string(),
                "preserve_recent_messages": {"type": "integer"},
                "verbatim_spans": {"type": "array", "items": _string()},
            }
        ),
    )


def summary_refinement_contract() -> ContractSpec:
    return _contract(
        "summary_refinement",
        _closed_object({"summary": _string()}),
    )


def history_compaction_selection_contract() -> ContractSpec:
    return _contract(
        "history_compaction_selection",
        _closed_object(
            {
                "criticality": {
                    "type": "string",
                    "enum": ["protect", "important", "ordinary", "compressible"],
                },
                "reason_code": {
                    "type": "string",
                    "enum": [
                        "redundant_progress",
                        "current_direction",
                        "constraint",
                        "unresolved_work",
                        "commitment",
                        "causal_fact",
                        "identifier_or_path",
                        "tool_outcome",
                        "exact_wording",
                        "other_important",
                    ],
                },
                "projection": _string(),
            }
        ),
    )


def history_best_anchor_contract() -> ContractSpec:
    return _contract(
        "history_best_anchor",
        _closed_object({"anchor": _string()}),
    )


def history_verbatim_selection_contract(line_ids: Iterable[str]) -> ContractSpec:
    identifiers = [str(item) for item in line_ids]
    if not identifiers:
        raise ValueError("history verbatim selection requires at least one line id")
    return _contract(
        "history_verbatim_selection",
        _closed_object(
            {
                "selected_line_ids": _array(
                    {"type": "string", "enum": identifiers}
                ),
                "reason": _string(),
            }
        ),
    )


def tool_result_best_anchor_contract() -> ContractSpec:
    return _contract(
        "tool_result_best_anchor",
        _closed_object({"anchor": _string()}),
    )


def tool_result_verbatim_selection_contract(fragment_ids: Iterable[str]) -> ContractSpec:
    identifiers = [str(item) for item in fragment_ids]
    if not identifiers:
        raise ValueError("tool-result verbatim selection requires at least one fragment id")
    return _contract(
        "tool_result_verbatim_selection",
        _closed_object(
            {
                "has": {"type": "boolean"},
                "ids": _array({"type": "string", "enum": identifiers}),
            }
        ),
    )


def tool_result_projection_contract() -> ContractSpec:
    return _contract(
        "tool_result_projection",
        _closed_object({"projection": _string()}),
    )


def evidence_projection_contract() -> ContractSpec:
    return _contract(
        "evidence_projection",
        _closed_object({"projection": _string()}),
    )


def prompt_instruction_projection_contract() -> ContractSpec:
    return _contract(
        "prompt_instruction_projection",
        _closed_object({"projection": _string()}),
    )


def prompt_instruction_selection_contract(
    instruction_references: Iterable[tuple[str, str]],
) -> ContractSpec:
    variants = [
        _closed_object(
            {
                "instruction_store": {
                    "type": "string",
                    "enum": [instruction_store],
                },
                "instruction_id": {
                    "type": "string",
                    "enum": [instruction_id],
                },
            }
        )
        for instruction_store, instruction_id in instruction_references
    ]
    if not variants:
        raise ValueError(
            "prompt instruction selection requires at least one candidate"
        )
    return _contract(
        "prompt_instruction_selection",
        _closed_object(
            {
                "operation_categories": _array(_string()),
                "selected_instructions": _array({"anyOf": variants}),
                "reason": _string(),
            }
        ),
    )


def note_selection_contract(note_ids: Iterable[str]) -> ContractSpec:
    identifiers = list(note_ids)
    if not identifiers:
        raise ValueError("note selection requires at least one candidate")
    return _contract(
        "note_selection",
        _closed_object(
            {
                "operation_categories": _array(_string()),
                "selected_note_ids": _array(
                    {"type": "string", "enum": identifiers}
                ),
                "reason": _string(),
            }
        ),
    )


def notes_compaction_contract() -> ContractSpec:
    return _contract(
        "notes_compaction",
        _closed_object(
            {
                "title": _string(),
                "content": _string(),
                "categories": _array(_string()),
            }
        ),
    )


def communication_status_contract() -> ContractSpec:
    return _contract(
        "communication_status",
        _closed_object(
            {
                "answer": _string(),
                "situation": _string(),
                "action": _string(),
                "reason": _string(),
                "importance": {
                    "type": "string",
                    "enum": ["minor", "normal", "major", "critical"],
                },
                "evidence_sequences": _array({"type": "integer"}),
                "uncertainty": _string(),
                "escalate_to_stronger_model": _boolean(),
                "escalation_reason": _string(),
            }
        ),
    )


def orchestrator_interaction_contract() -> ContractSpec:
    return _contract(
        "orchestrator_interaction",
        _closed_object(
            {
                "route": {
                    "type": "string",
                    "enum": ["respond", "orchestrate"],
                },
                "answer": _string(),
                "reason": _string(),
            }
        ),
    )


def autonomous_work_idea_contract() -> ContractSpec:
    return _contract(
        "autonomous_work_idea",
        _closed_object({
            "create": _boolean(),
            "objective": _string(),
            "worker_objective": _string(),
            "reason": _string(),
        }),
    )


def response_relevance_contract() -> ContractSpec:
    return _contract(
        "response_relevance",
        _closed_object(
            {
                "answer": _string(),
                "omitted_as_irrelevant": _array(_string()),
            }
        ),
    )


def audio_rendering_contract() -> ContractSpec:
    return _contract(
        "audio_rendering",
        _closed_object({"audio_text": _string()}),
    )


def presentation_evaluation_contract() -> ContractSpec:
    return _contract(
        "presentation_evaluation",
        _closed_object(
            {
                "acceptable": _boolean(),
                "reason": _string(),
                "missing_or_changed_information": _array(_string()),
                "irrelevant_operational_details": _array(_string()),
            }
        ),
    )



def completion_verdict_contract() -> ContractSpec:
    """One semantic responsibility: decide only whether the objective is complete."""
    return _contract(
        "completion_verdict",
        _closed_object({"complete": _boolean()}),
    )

def completion_evaluation_contract(
    evidence_sources: Iterable[tuple[str, str]] = (),
) -> ContractSpec:
    # Factor identical branches without widening the allowed (kind, id) pairs.
    # Repeating the full object schema per historical source made retained
    # conversations pay an ever-growing grammar and context-budget cost.
    sources_by_kind: dict[str, list[str]] = {}
    for source_kind, source_id in evidence_sources:
        identifiers = sources_by_kind.setdefault(source_kind, [])
        if source_id not in identifiers:
            identifiers.append(source_id)
    request_variants = [
        _closed_object(
            {
                "source_kind": {"type": "string", "enum": [source_kind]},
                "source_id": {"type": "string", "enum": source_ids},
                "purpose": _string(),
                "literal_query": _string(),
            }
        )
        for source_kind, source_ids in sources_by_kind.items()
    ]
    properties: dict[str, dict[str, Any]] = {
        "complete": _boolean(),
        "reason": _string(),
        "remaining_work": _array(_string()),
    }
    if request_variants:
        properties["evidence_requests"] = _array({"anyOf": request_variants})
    return _contract(
        "completion_evaluation",
        _closed_object(properties),
    )





def completion_evaluation_branch_contract(
    evidence_sources: Iterable[tuple[str, str]] = (),
) -> ContractSpec:
    """Provider-portable disjoint completion/remaining-work decision branches.

    Nested anyOf is in our supported JSON-schema subset; root anyOf,
    conditional if/then, maxItems and const are NOT supported. A successful
    outcome has no remaining_work key at all, so the model cannot produce
    complete=true with a contradictory nonempty array. An incomplete outcome
    must include the remaining_work field. Evidence-retrieval requests remain
    separately scoped to exact available (kind,id) pairs.
    """
    sources_by_kind: dict[str, list[str]] = {}
    for kind, source_id in evidence_sources:
        identifiers = sources_by_kind.setdefault(str(kind), [])
        if str(source_id) not in identifiers:
            identifiers.append(str(source_id))
    properties: dict[str, dict[str, Any]] = {
        "decision": {
            "anyOf": [
                _closed_object({
                    "complete": {"type": "boolean", "enum": [True]},
                    "reason": _string(),
                }),
                _closed_object({
                    "complete": {"type": "boolean", "enum": [False]},
                    "reason": _string(),
                    "remaining_work": _array(_string()),
                }),
            ],
        },
    }
    if sources_by_kind:
        request_variants = [
            _closed_object({
                "source_kind": {"type": "string", "enum": [kind]},
                "source_id": {"type": "string", "enum": ids},
                "purpose": _string(),
                "literal_query": _string(),
            })
            for kind, ids in sources_by_kind.items()
        ]
        properties["evidence_requests"] = _array({"anyOf": request_variants})
    return _contract("completion_evaluation_branch_v1", _closed_object(properties))


def normalize_completion_evaluation_branch(payload: dict[str, Any]) -> dict[str, Any]:
    """Extract flat controller fields after portable-schema validation.

    The provider's original nested JSON is retained verbatim in durable model
    response history. No fabricated proof or information is added here.
    """
    decision = payload["decision"]
    return {
        "complete": decision["complete"],
        "reason": decision["reason"],
        "remaining_work": decision.get("remaining_work", []),
        **({"evidence_requests": payload["evidence_requests"]}
           if "evidence_requests" in payload else {}),
    }


def agent_capability_selection_contract(capability_names: Iterable[str]) -> ContractSpec:
    """One semantic responsibility: choose the relevant capability set."""
    names = sorted({str(name) for name in capability_names if str(name).strip() and str(name) != "load_tools"})
    return _contract(
        "agent_capability_selection",
        _closed_object(
            {
                "capabilities": {
                    "type": "array",
                    "items": {"type": "string", "enum": names},
                },
            }
        ),
    )

def agent_tool_call_contract(tool_specs: Iterable[tuple]) -> ContractSpec:
    """One semantic responsibility: select concrete tool calls and arguments."""
    tool_call_variants: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in sorted(tool_specs, key=lambda value: str(value[0])):
        name = str(item[0])
        if name in seen:
            continue
        seen.add(name)
        input_schema = item[2]
        if not isinstance(input_schema, dict):
            raise TypeError(f"Tool {name!r} has no JSON object input schema")
        tool_call_variants.append(
            _closed_object(
                {
                    "tool_name": {"type": "string", "enum": [name]},
                    "arguments": deepcopy(input_schema),
                }
            )
        )
    if tool_call_variants:
        item_schema: dict[str, Any] = {"anyOf": tool_call_variants}
    else:
        item_schema = _closed_object({})
    return _contract(
        "agent_tool_call",
        _closed_object({"tool_calls": _array(item_schema)}),
    )


def caller_terminal_result_contract(semantic_schema: dict[str, Any]) -> ContractSpec:
    """A caller's explicit typed result, or an honest incomplete outcome.

    The result is an object, not JSON encoded inside an assistant-message
    string. No task-specific answer facts are inferred by the controller.
    """
    assert_portable_json_schema(semantic_schema, schema_name="caller_terminal_semantic_schema")
    if not semantic_schema.get("properties"):
        raise ValueError("Caller terminal result requires nonempty semantic schema")
    return _contract("caller_terminal_result_v1", _closed_object({
        "decision": {"anyOf": [
            _closed_object({"complete": {"type": "boolean", "enum": [True]},
                            "result": deepcopy(semantic_schema)}),
            _closed_object({"complete": {"type": "boolean", "enum": [False]},
                            "reason": _string()}),
        ]},
    }))


def agent_terminal_response_contract(*, allow_silent_completion: bool = False) -> ContractSpec:
    """One semantic responsibility: produce the terminal user-facing response."""
    return _contract(
        "agent_terminal_response",
        _closed_object(
            {
                "assistant_message": _string(),
                "silent_completion": (
                    _boolean()
                    if allow_silent_completion
                    else {"type": "boolean", "enum": [False]}
                ),
                "response_constraints": _closed_object(
                    {
                        "exact_word_count": {
                            "anyOf": [
                                {"type": "integer"},
                                {"type": "null"},
                            ]
                        }
                    }
                ),
            }
        ),
    )

def agent_action_contract(tool_specs: Iterable[tuple], *, allow_silent_completion: bool = False,
                          compact_foreground: bool = False) -> ContractSpec:
    if compact_foreground and allow_silent_completion:
        raise ValueError("Compact foreground actions require a user-facing response")
    tool_call_variants: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in sorted(tool_specs, key=lambda value: str(value[0])):
        name = str(item[0])
        if name in seen:
            continue
        seen.add(name)
        input_schema = item[2]
        if not isinstance(input_schema, dict):
            raise TypeError(f"Tool {name!r} has no JSON object input schema")
        tool_call_variants.append(
            _closed_object(
                {
                    "tool_name": {"type": "string", "enum": [name]},
                    "arguments": deepcopy(input_schema),
                }
            )
        )
    if tool_call_variants:
        tool_call_schema: dict[str, Any] = {"anyOf": tool_call_variants}
    else:
        # No enabled tool exists. Keep the array item grammar valid; any non-empty
        # array is rejected mechanically by action_from_payload because no tool
        # name can be enabled. Never use enum: []: llama.cpp turns an impossible
        # enum into a zero-width grammar production that can emit malformed JSON.
        tool_call_schema = _closed_object({})
    contract = _contract(
        "agent_action",
        _closed_object(
            {
                "assistant_message": _string(),
                "tool_calls": _array(tool_call_schema),
                "continue_loop": _boolean(),
                "silent_completion": _boolean() if allow_silent_completion else {"type": "boolean", "enum": [False]},
                "response_constraints": _closed_object(
                    {
                        "exact_word_count": {
                            "anyOf": [
                                {"type": "integer"},
                                {"type": "null"},
                            ]
                        }
                    }
                ),
                "status": _closed_object(
                    {
                        "just_happened": _string(),
                        "situation": _string(),
                        "action": _string(),
                        "reason": _string(),
                        "importance": {"type": "string", "enum": ["minor", "normal", "major", "critical"]},
                    }
                ),
                "questions": _array({"anyOf": [
                    # The validator requires an empty assumption for blocking
                    # questions. Encode that exact invariant during constrained
                    # decoding rather than repeatedly rejecting the same
                    # otherwise plausible model action after generation.
                    _closed_object({
                        "question": _string(),
                        "criticality": {"type": "string", "enum": ["blocking"]},
                        "importance": {"type": "string", "enum": ["minor", "normal", "major", "critical"]},
                        "reason": _string(),
                        "assumption_if_unanswered": {"type": "string", "enum": [""]},
                    }),
                    _closed_object({
                        "question": _string(),
                        "criticality": {"type": "string", "enum": ["optional"]},
                        "importance": {"type": "string", "enum": ["minor", "normal", "major", "critical"]},
                        "reason": _string(),
                        "assumption_if_unanswered": _string(),
                    }),
                ]}),
            }
        ),
    )
    if compact_foreground:
        for field in ("status", "continue_loop", "silent_completion"):
            del contract.json_schema["properties"][field]
            contract.json_schema["required"].remove(field)
    return contract


def history_analysis_contract() -> ContractSpec:
    return _contract(
        "history_analysis",
        _closed_object(
            {
                "goal_constraints": _array(_string()),
                "failure_evidence": _array(_string()),
                "candidate_root_causes": _array(_string()),
                "source_sequences": _array({"type": "integer"}),
                "wrong_strategy": _string(),
                "recommended_strategy": _string(),
                "uncertainties": _array(_string()),
            }
        ),
    )
