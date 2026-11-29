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
    NativeToolCallAccumulator,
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


def execute_verified_native_two_source_batch_once(
    runtime: AgentRuntime,
    *,
    session_id: str,
    calls: tuple[NativeToolCallEvidence, ...],
    original_provider_response_event_hash: str,
    expected_paths: tuple[str, str],
    cancel_check: Callable[[], bool],
    explicit_two_source_batch_opt_in: bool = False,
) -> NativeToolConversation:
    """Execute exactly two original provider-issued read-only AST calls once.

    This is deliberately distinct from the public single native-tool source
    dispatcher. Two calls must originate from ONE independently accepted
    provider response; each has a separate original provider-issued ID and
    different exact user-permitted file. No code execution, partial replay,
    unregistered tool or uncertain second attempt is authorized.
    """
    if explicit_two_source_batch_opt_in is not True or not callable(cancel_check):
        raise NativeToolCallProtocolError(
            'Explicit fresh native two-source batch authorization required'
        )
    if (type(expected_paths) is not tuple or len(expected_paths)!=2
            or not all(isinstance(p,str) and 1<=len(p)<=4096 for p in expected_paths)
            or expected_paths[0]==expected_paths[1]):
        raise NativeToolCallProtocolError('Two distinct exact source paths required')
    if (type(calls) is not tuple or len(calls)!=2
            or not all(type(call) is NativeToolCallEvidence for call in calls)
            or [call.index for call in calls]!=[0,1]
            or len({call.provider_call_id for call in calls})!=2
            or any(call.function_name!='python_source_structure' for call in calls)
            or tuple(call.arguments.get('path') for call in calls)!=expected_paths):
        raise NativeToolCallProtocolError(
            'Only two ordered registered source files from original native provider are allowed'
        )
    for call in calls:
        if (not _CALL_ID.fullmatch(call.provider_call_id)
                or not isinstance(call.argument_json,str)
                or len(call.argument_json)>4096
                or _json_arguments_strict(call.argument_json)!=call.arguments
                or set(call.arguments)!={'path'}):
            raise NativeToolCallProtocolError('Native batch function ID or source argument invalid')
    c=runtime.config.tools
    if (c.enabled!=['python_source_structure'] or not c.allow_stateful_tools
            or c.allow_side_effect_tools or not c.read_roots):
        raise NativeToolCallProtocolError('Registered read-only AST scope not authorized')
    _verified_cancelled(cancel_check)
    with session_execution_lock(runtime.history,session_id,blocking=False) as owned:
        if not owned:
            raise NativeToolCallProtocolError('Original native batch session already owned')
        state=runtime.create_or_load_session(session_id)
        runtime._refresh_state_from_history(state)
        originals=runtime.history.read_history(session_id)
        if not 4<=len(originals)<=4096:
            raise NativeToolCallProtocolError('Original native batch source history unavailable')
        previous=None
        for index,item in enumerate(originals):
            if item.session_id!=session_id or item.sequence!=index+1:
                raise NativeToolCallProtocolError('Native original batch source sequence was reordered')
            verify_event_integrity(item,previous)
            previous=item.hash
        if (originals[-1].event_type!='model_response_received'
                or originals[-1].hash!=original_provider_response_event_hash
                or any(e.event_type in ('model_call_failed','tool_error','tool_called','tool_result','turn_finished')
                       for e in originals)):
            raise NativeToolCallProtocolError('Only a new accepted original batch response may execute tools')
        received=originals[-1]
        if (received.payload.get('native_tool_action_accepted') is not True
                or received.payload.get('model_http_request_sent') is not True
                or received.payload.get('provider_native_tool_calls')!=[
                    call.bounded_metadata() for call in calls]):
            raise NativeToolCallProtocolError('Batch was not the exact accepted provider-native source')
        fragments=received.payload.get('provider_native_tool_fragments')
        if not isinstance(fragments,list) or not 1<=len(fragments)<=4096:
            raise NativeToolCallProtocolError('Original native batch fragments unavailable')
        parsed=NativeToolCallAccumulator(max_calls=2,max_chunks=4096)
        for frag in fragments:
            if not isinstance(frag,dict):
                raise NativeToolCallProtocolError('Native original provider fragment invalid')
            parsed.add({'choices':[{'index':0,'delta':{'tool_calls':[frag]}}]})
        if parsed.finish()!=calls:
            raise NativeToolCallProtocolError('Reconstructed actual provider native batch differs')
        requests=[e for e in originals if e.event_type=='model_request_sent']
        user=[e for e in originals if e.event_type=='message_added' and
              e.payload.get('message',{}).get('role')=='user']
        turns=[e for e in originals if e.event_type=='turn_started']
        if (len(requests)!=1 or len(user)!=1 or len(turns)!=1
                or received.payload.get('native_provider_request_event_hash')!=requests[0].hash
                or received.payload.get('call_id')!=requests[0].payload.get('call_id')
                or requests[0].payload.get('prompt_mode')!='native_function'
                or received.payload.get('prompt_mode')!='native_function'):
            raise NativeToolCallProtocolError('Original model request/response user authority mismatch')
        req=requests[0].payload.get('request')
        declared=req.get('tools') if isinstance(req,dict) else None
        if (not isinstance(req,dict) or req.get('model')!=runtime.config.model.profile_name
                or not isinstance(declared,list) or len(declared)!=1
                or declared[0].get('type')!='function'
                or not isinstance(declared[0].get('function'),dict)
                or declared[0]['function'].get('name')!='python_source_structure'
                or req.get('tool_choice')!='required'
                or not isinstance(req.get('messages'),list) or len(req['messages'])!=2
                or [m.get('role') for m in req['messages']]!=['system','user']
                or req['messages'][1].get('content')!=user[0].payload.get('message',{}).get('content')
                or user[0].payload['message'].get('metadata',{}).get('source')!='native_broker_original_user'
                or any(path not in req['messages'][1]['content'] for path in expected_paths)):
            raise NativeToolCallProtocolError('Original batch model catalog/user path authority not verified')
        # The original response has already been durably accepted by the
        # controller. If preflight refuses either source, record a separate,
        # read-only denial without a tool_called or tool_error: the provider
        # selected tools, but neither was actually executed. Never replay its
        # already-sent model request. Do not record raw paths/arguments here.
        def refuse_batch_preflight(code: str, cause: Exception | None = None) -> None:
            runtime.history.record_event(state, 'tool_preflight_denied', {
                'tool_name':'python_source_structure',
                'denial_code':code,
                'source_model_response_event_hash':received.hash,
                'source_model_request_event_hash':requests[0].hash,
                'native_tool_call_count':len(calls),
                'registered_tool_attempts':0,
                'automatic_retry_suppressed':True,
            })
            raise NativeToolCallProtocolError(
                'Native source batch preflight denied before any registered tool; no retry'
            ) from cause
        # Validate BOTH invocations and current tool permissions before
        # starting the first one. A malformed/unpermitted second source must
        # never cause the earlier source to be executed speculatively.
        prepared=[]
        resolved_sources=[]
        for call in calls:
            _verified_cancelled(cancel_check)
            try:
                tool=runtime.tools.get('python_source_structure')
                _validate_schema_value(call.arguments,tool.input_schema,
                                       path='native.python_source_structure')
                actual,context,invocation=runtime.tools.prepare(
                    call.function_name,call.arguments,runtime.config,state,
                    runtime_capabilities=runtime.tool_runtime_capabilities(state.session_id),
                    tool_call_id=call.provider_call_id,
                )
            except Exception as exc:
                refuse_batch_preflight('registered_tool_scope_or_arguments',exc)
            if (type(actual) is not PythonSourceStructureTool
                    or actual.kind!='stateful'
                    or actual.effective_kind(invocation.validated_input)!='stateful'
                    or declared[0]['function'].get('parameters')!=actual.input_schema):
                refuse_batch_preflight('registered_tool_schema_or_kind')
            # Source-schema validation alone does not check whether the path
            # actually exists inside the permitted workspace or meets the
            # registered source tool's two-megabyte limit. Resolve BOTH
            # files through the same permission-aware filesystem and check
            # their limits *before* recording/executing the first tool.
            # This advisory preflight does not read source bytes and does
            # not manufacture filesystem events; the real tool performs its
            # own permission and size checks again when it actually reads.
            try:
                selected=context.environment.filesystem.resolve_existing_file_path(
                    invocation.validated_input['path'],
                    cwd=context.environment.current_cwd,
                )
                size=selected.stat().st_size
                if not 0<=size<=actual.MAX_SOURCE_BYTES:
                    raise ValueError('Source size outside exact registered AST bound')
                resolved_sources.append(selected)
            except (OSError,RuntimeError,ValueError,TypeError) as exc:
                refuse_batch_preflight('source_missing_escaping_or_oversized',exc)
            prepared.append((call,actual,context,invocation))
        # Two different user-supplied path strings are not necessarily two
        # different files. Reject resolved symlink aliases and hard links to
        # one inode before executing either source tool. This is an advisory
        # atomic *preflight*, not an atomic filesystem snapshot: the actual
        # permissioned readers must still validate paths/bytes on execution.
        try:
            if (len(resolved_sources)!=2
                    or resolved_sources[0].samefile(resolved_sources[1])):
                raise ValueError('Two requested source paths resolve to the same file')
        except (OSError,ValueError) as exc:
            refuse_batch_preflight('source_same_physical_file_or_changed',exc)
        for call,tool,context,invocation in prepared:
            _verified_cancelled(cancel_check)
            invoked=runtime.history.record_event(state,'tool_called',{
                'tool_name':call.function_name,'tool_input':invocation.raw_input,
                'provider_call_id':call.provider_call_id,
                'provider_response_event_hash':received.hash,
            })
            try:
                _verified_cancelled(cancel_check)
                output=runtime.tools.execute_prepared(tool,context,invocation)
                if output.context_updates:
                    raise NativeToolCallProtocolError('Read-only batch tool requested context mutation')
                required=tool.required_generated_event_types(invocation.validated_input)
                observed={event.event_type for event in output.generated_events}
                if (not required<=observed or not observed<={'file_read_requested','filesystem_read'}
                        or any(e.derived_writes for e in output.generated_events)):
                    raise NativeToolCallProtocolError('Original source read events absent or unauthorized')
                for event in output.generated_events:
                    recorded=runtime.history.record_event(
                        state,event.event_type,event.payload,
                        metadata=event.metadata,derived_writes=event.derived_writes,
                    )
                    tool.generated_event_recorded(event,recorded,context)
            except Exception as exc:
                runtime.history.record_event(state,'tool_error',{
                    'tool_name':call.function_name,'tool_input':invocation.raw_input,
                    'provider_call_id':call.provider_call_id,
                    'provider_response_event_hash':received.hash,
                    'provider_tool_called_event_hash':invoked.hash,
                    'error_type':type(exc).__name__,
                    'error':'Registered native batch source call did not complete; no replay',
                })
                raise NativeToolCallProtocolError('Registered native batch read failed; no retry') from exc
            runtime.history.record_event(state,'tool_result',{
                'tool_name':call.function_name,'raw_input':invocation.raw_input,
                'validated_input':invocation.validated_input,
                'output':to_jsonable(output.output),
                'provider_call_id':call.provider_call_id,
                'provider_response_event_hash':received.hash,
                'provider_tool_called_event_hash':invoked.hash,
            })
        return serialize_verified_native_tool_turn(
            calls,runtime.history.read_history(session_id),
            original_provider_response_event_hash=received.hash,
            permitted_function_names=frozenset({'python_source_structure'}),
        )
