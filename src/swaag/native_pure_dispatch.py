"""Default-off native provider ID -> authorized PURE tool -> durable result.

This is an explicit, independently called adapter, NOT activated by the
production JSON-action model loop. The original native response must already
be accepted and source-linked to an actual prior model request that advertised
precisely the tool schema. No native call can execute merely because model
text, a fake `tool_call_id`, or an old failed model request named a tool.

Only the exact repository-owned calculator (PURE) and Python AST source
reader (stateful but read-only) are available through separate explicit entry
points; all side-effect tools, unknown or delegated functions and missing
cancellation authority are rejected. An incomplete prior tool attempt may
never be replayed automatically, even when a previous worker crashed.
"""
from __future__ import annotations

import ast
from collections.abc import Callable
from typing import TYPE_CHECKING

from swaag.events import verify_event_integrity
from swaag.native_tool_messages import (
    NativeToolConversation,
    serialize_verified_native_tool_turn,
)
from swaag.native_tool_protocol import (
    NativeToolCallEvidence,
    NativeToolCallProtocolError,
    _json_arguments_strict,
    _CALL_ID,
)
from swaag.session_lock import session_execution_lock
from swaag.tools.base import _validate_schema_value
from swaag.tools.builtin import CalculatorTool, PythonSourceStructureTool
from swaag.utils import to_jsonable

if TYPE_CHECKING:
    from swaag.runtime import AgentRuntime


def _verified_cancelled(cancel_check: Callable[[], bool] | None) -> None:
    if cancel_check is None:
        return
    try:
        should_cancel = cancel_check()
    except Exception as exc:
        raise NativeToolCallProtocolError(
            "Native tool cancellation authority could not be verified"
        ) from exc
    if not isinstance(should_cancel, bool):
        raise NativeToolCallProtocolError(
            "Native tool cancellation authority was not a verified boolean"
        )
    if should_cancel:
        raise NativeToolCallProtocolError(
            "Native tool transaction canceled before tool execution"
        )


def _bounded_native_calculator_argument(raw_expression: object) -> None:
    """Protect the pure calculator thread from unbounded native model math.

    An arbitrary exponent can continue burning CPU or allocating memory even
    after the tool executor raises a timeout. Restrict this experimental
    native-only adapter to a small expression, without changing the normal
    calculator tool's established API or successful use cases.
    """
    if not isinstance(raw_expression, str) or not 1 <= len(raw_expression) <= 128:
        raise NativeToolCallProtocolError("Native calculator expression exceeds bounded input")
    try:
        root = ast.parse(raw_expression, mode="eval")
    except (ValueError, SyntaxError, RecursionError) as exc:
        raise NativeToolCallProtocolError("Native calculator expression has invalid syntax") from exc
    nodes = list(ast.walk(root))
    if len(nodes) > 32:
        raise NativeToolCallProtocolError("Native calculator expression has too many operations")
    powers = 0
    for node in nodes:
        if isinstance(node, ast.Constant):
            if type(node.value) not in (float, int) or abs(node.value) > 1_000_000:
                raise NativeToolCallProtocolError("Native calculator operands exceed bounded range")
        if isinstance(node, ast.Pow):
            powers += 1
    if powers > 1:
        raise NativeToolCallProtocolError("Native calculator nested exponentiation is not allowed")
    for node in nodes:
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if (not isinstance(node.right, ast.Constant)
                    or type(node.right.value) is not int
                    or not 0 <= node.right.value <= 12):
                raise NativeToolCallProtocolError("Native calculator exponent is not bounded")


def _execute_verified_native_single_read_only_tool_once(
    runtime: AgentRuntime,
    *,
    session_id: str,
    calls: tuple[NativeToolCallEvidence, ...],
    original_provider_response_event_hash: str,
    permitted_function_names: frozenset[str],
    native_execution_opt_in: bool = False,
    cancel_check: Callable[[], bool] | None = None,
    read_only_source: bool = False,
    allow_one_prior_completed_native_tool: bool = False,
) -> NativeToolConversation:
    """Perform one independently admitted registered read-only tool, once only.

    The caller must already have accepted a provider-native response under a
    tool-enabled actual model request and recorded both in durable history.
    This function cannot create such evidence or contact the provider.
    No model HTTP call is performed and no implicit replay is attempted.
    """
    if native_execution_opt_in is not True:
        raise NativeToolCallProtocolError("Explicit native pure tool execution opt-in required")
    if not callable(cancel_check):
        raise NativeToolCallProtocolError(
            "Native execution requires an explicit live cancellation authority check"
        )
    if len(calls) != 1 or not isinstance(calls[0], NativeToolCallEvidence):
        raise NativeToolCallProtocolError("Only one source-verified native pure function call is supported")
    if not isinstance(permitted_function_names, frozenset) or len(permitted_function_names) != 1:
        raise NativeToolCallProtocolError("Exactly one explicitly offered pure function is required")
    if read_only_source:
        if permitted_function_names != frozenset({"python_source_structure"}):
            raise NativeToolCallProtocolError("Native source inspection permits only the scoped Python AST reader")
        if runtime.config.tools.allow_side_effect_tools or not runtime.config.tools.allow_stateful_tools:
            raise NativeToolCallProtocolError(
                "Native source reader requires stateful read permission and side-effect tools disabled"
            )
        if not runtime.config.tools.read_roots:
            raise NativeToolCallProtocolError("Native source reader requires explicit filesystem read roots")
    else:
        if permitted_function_names != frozenset({"calculator"}):
            raise NativeToolCallProtocolError("Experimental native execution permits only registered PURE calculator")
        if runtime.config.tools.allow_side_effect_tools or runtime.config.tools.allow_stateful_tools:
            raise NativeToolCallProtocolError(
                "Native pure adapter requires side-effect AND stateful tool execution disabled"
            )
    call = calls[0]
    if call.index != 0 or call.function_name not in permitted_function_names:
        raise NativeToolCallProtocolError("Native provider function not in the exact permitted catalog")
    if (not isinstance(call.provider_call_id, str)
            or not _CALL_ID.fullmatch(call.provider_call_id)
            or not isinstance(call.argument_json, str)
            or len(call.argument_json) > 4096
            or _json_arguments_strict(call.argument_json) != call.arguments):
        raise NativeToolCallProtocolError("Original native provider tool ID or arguments invalid")
    if read_only_source:
        source_path = call.arguments.get("path")
        if (not isinstance(source_path, str)
                or not 1 <= len(source_path) <= 4096
                or "\x00" in source_path):
            raise NativeToolCallProtocolError("Native Python source path invalid or too long")
    else:
        _bounded_native_calculator_argument(call.arguments.get("expression"))
    _verified_cancelled(cancel_check)

    # Nonblocking cross-process ownership: another active turn never has its
    # original source history or tool state silently modified by this adapter.
    with session_execution_lock(runtime.history, session_id, blocking=False) as owned:
        if not owned:
            raise NativeToolCallProtocolError("Native session already owned by another active turn")
        state = runtime.create_or_load_session(session_id)
        runtime._refresh_state_from_history(state)
        originals = runtime.history.read_history(state.session_id)
        if not originals or len(originals) > 4096:
            raise NativeToolCallProtocolError("Missing or overlong original native request session")
        previous_hash = None
        previous_seq = 0
        for event in originals:
            if event.session_id != session_id or event.sequence != previous_seq + 1:
                raise NativeToolCallProtocolError("Native source history session or sequence mismatch")
            verify_event_integrity(event, previous_hash)
            previous_hash, previous_seq = event.hash, event.sequence
            if event.payload.get("provider_call_id") == call.provider_call_id:
                # This includes a previous tool_called WITHOUT a result, a
                # previous completed result, or a durable tool_error.
                raise NativeToolCallProtocolError(
                    "Provider-native tool ID already attempted; never replay an uncertain effect"
                )
        matches = [e for e in originals if e.hash == original_provider_response_event_hash]
        if len(matches) != 1 or matches[0].event_type != "model_response_received":
            raise NativeToolCallProtocolError("Exact accepted native provider response is missing")
        model_response = matches[0]
        # An older accepted provider response is not authority to execute
        # after a new user instruction, cancellation, worker completion or
        # other durable event changed the session's current decision point.
        if originals[-1].hash != model_response.hash:
            raise NativeToolCallProtocolError(
                "Native provider response is no longer the latest source event"
            )
        if (model_response.payload.get("native_tool_action_accepted") is not True
                or model_response.payload.get("model_http_request_sent") is not True
                or model_response.payload.get("provider_native_tool_calls") != [call.bounded_metadata()]):
            raise NativeToolCallProtocolError("Model response lacks exact native provider origin or accepted call")
        source_request_hash = model_response.payload.get("native_provider_request_event_hash")
        requests = [e for e in originals if e.hash == source_request_hash
                    and e.event_type == "model_request_sent"
                    and e.sequence < model_response.sequence]
        if len(requests) != 1:
            raise NativeToolCallProtocolError("Accepted native tool call lacks a matching original model request")
        source_req = requests[0]
        if (source_req.payload.get("prompt_mode") != "native_function"
                or model_response.payload.get("prompt_mode") != "native_function"
                or source_req.payload.get("call_id") != model_response.payload.get("call_id")
                or not isinstance(source_req.payload.get("call_id"), str)
                or not source_req.payload.get("call_id")):
            raise NativeToolCallProtocolError("Model request and native response original source identity mismatch")
        request = source_req.payload.get("request")
        if not isinstance(request, dict) or not isinstance(request.get("messages"), list):
            raise NativeToolCallProtocolError("Original model request lacks native role messages")
        catalog = request.get("tools")
        if not isinstance(catalog, list) or len(catalog) != 1:
            raise NativeToolCallProtocolError("Exactly one native function schema must have been offered")
        spec = catalog[0]
        if not isinstance(spec, dict) or spec.get("type") != "function":
            raise NativeToolCallProtocolError("Native request did not offer a valid function tool")
        declared = spec.get("function")
        if not isinstance(declared, dict) or declared.get("name") != call.function_name:
            raise NativeToolCallProtocolError("Native tool was not advertised in the original request")
        if request.get("tool_choice") != "required":
            raise NativeToolCallProtocolError("Original native tool choice was not explicitly required")
        _verified_cancelled(cancel_check)

        # Reuse the exact repository-owned tool registration, schema
        # validation, configured names, context and effect policy. No bypass
        # or fallback to a different tool when a provider requests unknown.
        try:
            registered_tool = runtime.tools.get(call.function_name)
            _validate_schema_value(
                call.arguments, registered_tool.input_schema,
                path=f"native.{call.function_name}",
            )
            tool, context, invocation = runtime.tools.prepare(
                call.function_name, call.arguments, runtime.config, state,
                runtime_capabilities=runtime.tool_runtime_capabilities(state.session_id),
                tool_call_id=call.provider_call_id,
            )
        except Exception as exc:
            raise NativeToolCallProtocolError(
                "Native function was denied by registered tool policy or input schema"
            ) from exc
        required_tool_kind = "stateful" if read_only_source else "pure"
        registered_exact_class = PythonSourceStructureTool if read_only_source else CalculatorTool
        if (declared.get("parameters") != tool.input_schema
                or type(tool) is not registered_exact_class
                or tool.kind != required_tool_kind
                or tool.effective_kind(invocation.validated_input) != required_tool_kind):
            raise NativeToolCallProtocolError(
                "Native tool schema differs from registered read-only tool or permission policy"
            )
        _verified_cancelled(cancel_check)
        invoked = runtime.history.record_event(state, "tool_called", {
            "tool_name": call.function_name,
            "tool_input": invocation.raw_input,
            "provider_call_id": call.provider_call_id,
            "provider_response_event_hash": model_response.hash,
        })
        try:
            _verified_cancelled(cancel_check)
            result = runtime.tools.execute_prepared(tool, context, invocation)
            if result.context_updates:
                raise NativeToolCallProtocolError(
                    "Native read-only tool unexpectedly requested context mutation"
                )
            if read_only_source:
                required = tool.required_generated_event_types(invocation.validated_input)
                observed = {event.event_type for event in result.generated_events}
                if not required <= observed:
                    raise NativeToolCallProtocolError(
                        "Native source reader completed without required original filesystem read events"
                    )
                if not observed <= {"file_read_requested", "filesystem_read"}:
                    raise NativeToolCallProtocolError(
                        "Native source reader returned unexpected generated event types"
                    )
                if any(event.derived_writes for event in result.generated_events):
                    raise NativeToolCallProtocolError(
                        "Native read-only source events must not contain derived file writes"
                    )
                for event in result.generated_events:
                    recorded = runtime.history.record_event(
                        state, event.event_type, event.payload,
                        metadata=event.metadata, derived_writes=event.derived_writes,
                    )
                    tool.generated_event_recorded(event, recorded, context)
            elif result.generated_events:
                raise NativeToolCallProtocolError(
                    "Native PURE calculator unexpectedly returned generated effects"
                )
        except Exception as exc:
            # The original attempt, including a post-call failure, is durable.
            # No native result is synthesized, and a second run with this ID
            # always refuses replay even if this was an interrupted process.
            runtime.history.record_event(state, "tool_error", {
                "tool_name": call.function_name,
                "tool_input": invocation.raw_input,
                "provider_call_id": call.provider_call_id,
                "provider_response_event_hash": model_response.hash,
                "provider_tool_called_event_hash": invoked.hash,
                "error_type": type(exc).__name__,
                "error": "Native read-only tool did not complete a verified response",
            })
            raise NativeToolCallProtocolError("Native read-only tool execution failed; no retry") from exc

        runtime.history.record_event(state, "tool_result", {
            "tool_name": call.function_name,
            "raw_input": invocation.raw_input,
            "validated_input": invocation.validated_input,
            "output": to_jsonable(result.output),
            "provider_call_id": call.provider_call_id,
            "provider_response_event_hash": model_response.hash,
            "provider_tool_called_event_hash": invoked.hash,
        })
        return serialize_verified_native_tool_turn(
            calls,
            runtime.history.read_history(state.session_id),
            original_provider_response_event_hash=model_response.hash,
            permitted_function_names=permitted_function_names,
            max_prior_completed_native_calls=(1 if allow_one_prior_completed_native_tool else 0),
        )


def execute_verified_native_pure_tool_once(
    runtime: AgentRuntime,
    *,
    session_id: str,
    calls: tuple[NativeToolCallEvidence, ...],
    original_provider_response_event_hash: str,
    permitted_function_names: frozenset[str],
    native_execution_opt_in: bool = False,
    cancel_check: Callable[[], bool] | None = None,
) -> NativeToolConversation:
    """Execute only the registered PURE calculator with original provenance."""
    return _execute_verified_native_single_read_only_tool_once(
        runtime, session_id=session_id, calls=calls,
        original_provider_response_event_hash=original_provider_response_event_hash,
        permitted_function_names=permitted_function_names,
        native_execution_opt_in=native_execution_opt_in,
        cancel_check=cancel_check,
        read_only_source=False,
    )


def execute_verified_native_source_inspection_once(
    runtime: AgentRuntime,
    *,
    session_id: str,
    calls: tuple[NativeToolCallEvidence, ...],
    original_provider_response_event_hash: str,
    permitted_function_names: frozenset[str],
    native_execution_opt_in: bool = False,
    cancel_check: Callable[[], bool] | None = None,
    allow_one_prior_completed_native_tool: bool = False,
) -> NativeToolConversation:
    """Execute only the scoped stateful Python AST source reader, no writes."""
    return _execute_verified_native_single_read_only_tool_once(
        runtime, session_id=session_id, calls=calls,
        original_provider_response_event_hash=original_provider_response_event_hash,
        permitted_function_names=permitted_function_names,
        native_execution_opt_in=native_execution_opt_in,
        cancel_check=cancel_check,
        read_only_source=True,
        allow_one_prior_completed_native_tool=allow_one_prior_completed_native_tool,
    )
