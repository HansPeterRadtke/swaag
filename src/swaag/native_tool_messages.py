"""Provenance-checked native assistant/tool message serialization, no execution.

This module is deliberately independent of the active JSON-action agent.
Calling it does not execute a tool or send a provider/model request. The
owning future native adapter must *separately* validate each tool's runtime
permissions and actual execution before it may create the accepted events.
Do not mistake a hash-valid local event for a provider authentication token.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from typing import Any, Iterable

from swaag.events import verify_event_integrity
from swaag.native_tool_protocol import (
    NativeToolCallEvidence,
    NativeToolCallProtocolError,
    _json_arguments_strict,
    _CALL_ID,
    _FUNCTION,
    NativeToolCallAccumulator,
)
from swaag.types import HistoryEvent
# Use strict JSON: NaN/Infinity are not valid native tool response content.

_HASH = re.compile(r"[0-9a-f]{64}\Z", re.ASCII)


@dataclass(frozen=True, slots=True)
class NativeToolConversation:
    """Canonical native wire messages plus a source-event audit projection."""
    messages: tuple[dict[str, Any], ...]
    source_references: tuple[dict[str, Any], ...]
    source_session_id: str
    original_provider_response_event_hash: str


def serialize_verified_native_tool_turn(
    calls: tuple[NativeToolCallEvidence, ...],
    events: Iterable[HistoryEvent],
    *,
    original_provider_response_event_hash: str,
    permitted_function_names: frozenset[str],
    max_original_events: int = 4096,
    max_tool_result_chars: int = 1_048_576,
    max_prior_completed_native_calls: int = 0,
) -> NativeToolConversation:
    """Serialize ONLY source-linked, previously authorized native tool events.

    Validates the complete original append-only event hash chain, an explicit
    accepted provider-native response event, and exactly one tool-called and
    tool-result event linked to each original provider-issued ID. This is
    transport-only. No permissions are elevated and no tools are executed.
    """
    if not 1 <= len(calls) <= 16:
        raise NativeToolCallProtocolError("Native tool transcript needs one to sixteen original calls")
    if not isinstance(permitted_function_names, frozenset) or not permitted_function_names:
        raise NativeToolCallProtocolError("Explicit nonempty permitted native function catalog required")
    if not isinstance(original_provider_response_event_hash, str) or not _HASH.fullmatch(original_provider_response_event_hash):
        raise NativeToolCallProtocolError("Exact original provider response event SHA-256 required")
    if not isinstance(max_original_events, int) or not 3 <= max_original_events <= 1_000_000:
        raise NativeToolCallProtocolError("Original event chain limit must be bounded")
    if not isinstance(max_tool_result_chars, int) or not 1 <= max_tool_result_chars <= 4_194_304:
        raise NativeToolCallProtocolError("Native tool-result size must be bounded")
    if type(max_prior_completed_native_calls) is not int or max_prior_completed_native_calls not in (0,1):
        raise NativeToolCallProtocolError("At most one previously completed source-linked native tool may be retained")
    # Do not materialize an unbounded provider/user-supplied event iterator
    # before applying the configured source-history bound.
    collected = []
    for event in events:
        if len(collected) == max_original_events:
            raise NativeToolCallProtocolError("Original source event chain missing or exceeds bound")
        collected.append(event)
    originals = tuple(collected)
    if not originals:
        raise NativeToolCallProtocolError("Original source event chain missing or exceeds bound")
    prior = None
    source_session_id = originals[0].session_id
    previous_sequence = 0
    for event in originals:
        if event.session_id != source_session_id or event.sequence != previous_sequence + 1:
            raise NativeToolCallProtocolError("Mixed session or missing/reordered original event sequence")
        verify_event_integrity(event, prior)
        previous_sequence = event.sequence
        prior = event.hash
    matched = [event for event in originals if event.hash == original_provider_response_event_hash]
    if len(matched) != 1 or matched[0].event_type != "model_response_received":
        raise NativeToolCallProtocolError("No exact original provider-native response event")
    original_response = matched[0]
    if original_response.payload.get("native_tool_action_accepted") is not True:
        raise NativeToolCallProtocolError("Native provider response was not separately accepted")
    trusted_metadata = original_response.payload.get("provider_native_tool_calls")
    if not isinstance(trusted_metadata, list) or trusted_metadata != [call.bounded_metadata() for call in calls]:
        raise NativeToolCallProtocolError("Original provider function-call IDs/arguments differ from source event")

    calls_by_id = {}
    for index, call in enumerate(calls):
        if type(call.index) is not int or call.index != index:
            raise NativeToolCallProtocolError("Provider native calls are not in original index order")
        if (not isinstance(call.provider_call_id, str)
                or not _CALL_ID.fullmatch(call.provider_call_id)
                or call.provider_call_id in calls_by_id):
            raise NativeToolCallProtocolError("Duplicate, missing or invalid original provider function-call ID")
        if not isinstance(call.function_name, str) or not _FUNCTION.fullmatch(call.function_name):
            raise NativeToolCallProtocolError("Invalid original provider function name")
        if call.function_name not in permitted_function_names:
            raise NativeToolCallProtocolError("Unpermitted provider function cannot be serialized")
        # The exact raw bytes from the original native model stream matter.
        # Do not silently replace them with normalized JSON or transformed
        # model-visible arguments before reintroducing them to the backend.
        if not isinstance(call.argument_json, str) or len(call.argument_json) > 262_144:
            raise NativeToolCallProtocolError("Unbounded original provider function arguments")
        if _json_arguments_strict(call.argument_json) != call.arguments:
            raise NativeToolCallProtocolError("Original provider argument JSON does not match parsed arguments")
        calls_by_id[call.provider_call_id] = call

    # This optional continuation is tightly bounded to ONE earlier completed
    # registered native tool. Re-prove that preceding tool against its exact
    # original accepted provider response and *complete historical source
    # prefix*, rather than silently ignoring an unrelated call ID. The
    # default serializer remains strictly one-original-response-only.
    prior_events=[e for e in originals if
                  e.sequence < original_response.sequence
                  and e.event_type in {"tool_called","tool_result"}
                  and e.payload.get("provider_call_id") not in calls_by_id]
    verified_prior_ids: frozenset[str] = frozenset()
    if prior_events:
        ids={e.payload.get("provider_call_id") for e in prior_events}
        if (max_prior_completed_native_calls != 1 or len(ids)!=1
                or not all(isinstance(i,str) for i in ids)
                or len(prior_events)!=2
                or [e.event_type for e in prior_events]!=["tool_called","tool_result"]):
            raise NativeToolCallProtocolError("Unverified previous native tool or duplicated prior effect")
        old_call,old_result=prior_events
        old_response=[e for e in originals if
                      e.hash==old_call.payload.get("provider_response_event_hash")
                      and e.event_type=="model_response_received"
                      and e.sequence<old_call.sequence]
        if (len(old_response)!=1
                or old_result.payload.get("provider_response_event_hash")!=old_response[0].hash):
            raise NativeToolCallProtocolError("Prior native tool lacks accepted model response source")
        old_fragments=old_response[0].payload.get("provider_native_tool_fragments")
        if not isinstance(old_fragments,list) or not 1<=len(old_fragments)<=4096:
            raise NativeToolCallProtocolError("Prior model-native source fragments missing")
        old_decoder=NativeToolCallAccumulator(max_calls=1,max_chunks=4096)
        for frame in old_fragments:
            if not isinstance(frame,dict):
                raise NativeToolCallProtocolError("Prior original provider-native fragment invalid")
            old_decoder.add({"choices":[{"index":0,"delta":{"tool_calls":[frame]}}]})
        old_calls=old_decoder.finish()
        if len(old_calls)!=1 or old_calls[0].provider_call_id not in ids:
            raise NativeToolCallProtocolError("Previous real provider native function ID inconsistent")
        source_prefix=originals[:old_result.sequence]
        earlier=serialize_verified_native_tool_turn(
            old_calls,source_prefix,
            original_provider_response_event_hash=old_response[0].hash,
            permitted_function_names=frozenset({old_calls[0].function_name}),
            max_original_events=max_original_events,
            max_tool_result_chars=max_tool_result_chars,
            max_prior_completed_native_calls=0,
        )
        if (len(earlier.source_references)!=1
                or earlier.source_references[0]["source_tool_result_hash"]!=old_result.hash):
            raise NativeToolCallProtocolError("Prior native tool result was not fully source verified")
        verified_prior_ids=frozenset(ids)

    calls_seen: dict[str, HistoryEvent] = {}
    results_seen: dict[str, HistoryEvent] = {}
    for event in originals:
        cid = event.payload.get("provider_call_id")
        if cid is None:
            continue
        if cid in verified_prior_ids and event.sequence < original_response.sequence:
            # Complete previous response/tool was independently validated
            # against its ORIGINAL prefix; never authorize it again here.
            continue
        if event.event_type not in {"tool_called", "tool_result"} or cid not in calls_by_id:
            raise NativeToolCallProtocolError("Unknown native function-call identity in source chain")
        if event.sequence <= original_response.sequence:
            raise NativeToolCallProtocolError("Tool event predates accepted native provider function call")
        call = calls_by_id[cid]
        if event.payload.get("provider_response_event_hash") != original_response.hash:
            raise NativeToolCallProtocolError("Tool event does not reference exact original provider response")
        if event.payload.get("tool_name") != call.function_name:
            raise NativeToolCallProtocolError("Tool event name conflicts with original provider function")
        if event.event_type == "tool_called":
            if cid in calls_seen or event.payload.get("tool_input") != call.arguments:
                raise NativeToolCallProtocolError("Duplicated or modified native tool call inputs")
            if cid in results_seen:
                raise NativeToolCallProtocolError("Native tool result occurred before the original call")
            calls_seen[cid] = event
        else:
            called = calls_seen.get(cid)
            if called is None or cid in results_seen:
                raise NativeToolCallProtocolError("Orphaned, repeated or premature native tool result")
            if event.payload.get("provider_tool_called_event_hash") != called.hash:
                raise NativeToolCallProtocolError("Tool result not linked to the exact original tool invocation")
            if "output" not in event.payload:
                raise NativeToolCallProtocolError("Missing original native tool-result output")
            results_seen[cid] = event

    if set(calls_seen) != set(calls_by_id) or set(results_seen) != set(calls_by_id):
        raise NativeToolCallProtocolError("Not every original native tool has one completed source receipt")

    assistant = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": call.provider_call_id, "type": "function",
             "function": {"name": call.function_name, "arguments": call.argument_json}}
            for call in calls
        ],
    }
    messages = [assistant]
    references = []
    for call in calls:
        receipt = results_seen[call.provider_call_id]
        source_call = calls_seen[call.provider_call_id]
        try:
            output = json.dumps(
                receipt.payload["output"], sort_keys=True, ensure_ascii=True,
                separators=(",", ":"), allow_nan=False,
            )
        except (TypeError, ValueError, OverflowError, UnicodeError, RecursionError) as exc:
            raise NativeToolCallProtocolError("Native tool result is not finite valid JSON") from exc
        if len(output) > max_tool_result_chars:
            raise NativeToolCallProtocolError("Tool result too large for authorized native response; no truncation")
        messages.append({"role": "tool", "tool_call_id": call.provider_call_id, "content": output})
        references.append({
            "provider_call_id": call.provider_call_id,
            "source_session_id": source_session_id,
            "source_provider_response_event_hash": original_response.hash,
            "source_tool_called_sequence": source_call.sequence,
            "source_tool_called_hash": source_call.hash,
            "source_tool_result_sequence": receipt.sequence,
            "source_tool_result_hash": receipt.hash,
            "original_argument_sha256": hashlib.sha256(call.argument_json.encode()).hexdigest(),
            "model_visible_tool_result_sha256": hashlib.sha256(output.encode()).hexdigest(),
        })
    return NativeToolConversation(
        messages=tuple(messages),
        source_references=tuple(references),
        source_session_id=source_session_id,
        original_provider_response_event_hash=original_response.hash,
    )
