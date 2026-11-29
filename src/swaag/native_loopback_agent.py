"""Default-off source-verified native function exchange on LOOPBACK only.

This is the first end-to-end native provider-SSE -> permissioned SWAAG tool
transaction, using the real LlamaCppClient stream parser and HistoryStore.
It intentionally rejects nonloopback model endpoints: shared resident models
require a separately admitted, broker-tracked production adapter and distinct
real-model acceptance. The normal JSON-action agent is never changed.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from hashlib import sha256
from ipaddress import ip_address
import json
import os
import time
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import requests

from swaag.model import (
    LlamaCppClient, ModelNativeToolResponseUnsupported,
)
from swaag.events import verify_event_integrity
from swaag.native_tool_protocol import NativeToolCallAccumulator
from swaag.native_tool_messages import (
    NativeToolConversation, serialize_verified_native_tool_turn,
)
from swaag.native_pure_dispatch import (
    execute_verified_native_pure_tool_once,
    execute_verified_native_source_inspection_once,
    execute_verified_native_two_source_batch_once,
)
from swaag.session_lock import session_execution_lock
from swaag.tools.builtin import CalculatorTool, PythonSourceStructureTool
from swaag.native_tool_protocol import NativeToolCallProtocolError
from swaag.types import Message
from swaag.utils import utc_now_iso

if TYPE_CHECKING:
    from swaag.runtime import AgentRuntime


_ALLOWED = {"calculator": CalculatorTool, "python_source_structure": PythonSourceStructureTool}


@dataclass(frozen=True, slots=True)
class NativeBrokerAdmission:
    """Explicit separate broker verifier's one-request shared-model authority.

    Ordinary public loopback functions do not accept this object. A private
    multi-turn adapter must independently reverify it before every provider
    model POST; merely constructing this record is not resource admission.
    """
    owner: str
    lease_id: str
    model_alias: str
    base_url: str
    verified_at: str


def _broker_private_native_root() -> str:
    """Explicit process-local numeric Thor endpoint; NEVER publish overlay IPs.

    A missing source setting is a denial, not a reason to infer the server from
    another model service, a port scan, a shared cache or a default address.
    """
    raw=os.environ.get("SWAAG_BROKERED_NATIVE_MODEL_URL", "").strip()
    try:
        parsed=urlsplit(raw)
        eligible=(parsed.scheme=="http" and not parsed.username and not parsed.password
                  and not parsed.query and not parsed.fragment
                  and parsed.path.rstrip("/") in ("", "/v1")
                  and bool(parsed.hostname) and parsed.port==14833)
    except ValueError as exc:
        raise NativeToolCallProtocolError("Private native model URL is malformed") from exc
    if not eligible:
        raise NativeToolCallProtocolError("Exact protected private native model URL was not provided")
    try:
        target=ip_address(parsed.hostname)
    except ValueError as exc:
        raise NativeToolCallProtocolError("Private native model URL requires numeric IP") from exc
    if (target.version!=4 or not target.is_private or target.is_loopback or target.is_link_local
            or target.is_unspecified or target.is_multicast):
        raise NativeToolCallProtocolError("Unrecognized private native model endpoint")
    return f"http://{parsed.hostname}:{parsed.port}"


def _native_model_root(runtime: AgentRuntime, broker: NativeBrokerAdmission | None) -> str:
    if broker is None:
        return _loopback_root(runtime)
    if type(broker) is not NativeBrokerAdmission:
        raise NativeToolCallProtocolError("Only an explicitly verified native broker admission is allowed")
    u = urlsplit(runtime.config.model.base_url)
    if (u.scheme != "http" or u.username or u.password or u.fragment or u.query
            or u.path.rstrip("/") not in ("", "/v1") or not u.hostname or not u.port):
        raise NativeToolCallProtocolError("Brokered native endpoint must be a numeric private address")
    try:
        ip=ip_address(u.hostname)
    except ValueError as exc:
        raise NativeToolCallProtocolError("Brokered native endpoint must not use DNS") from exc
    if (not ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_unspecified
            or broker.owner!="owner-20261128-swaag-core"
            or broker.model_alias!=runtime.config.model.profile_name
            or broker.base_url!=f"{u.scheme}://{u.hostname}:{u.port}"
            or runtime.config.model.api_key_env.strip()
            or runtime.config.model.completion_endpoint!="/chat/completions"
            or runtime.config.model.max_retries != 0):
        raise NativeToolCallProtocolError("Shared model permission, identity or native transport was not attested")
    # Only the explicit process-local owner model source is admissible; do
    # not hardcode or publish actual private overlay network addresses.
    if (broker.base_url!=_broker_private_native_root() or
            broker.model_alias!="qwen3-coder-30b-a3b-instruct-q4-k-m"):
        raise NativeToolCallProtocolError("Unknown shared model source; no fallback")
    return broker.base_url


def _require_native_cancel_authority(callback: Callable[[], bool]) -> None:
    """Only an actually observed False permits another native model effect."""
    if not callable(callback):
        raise NativeToolCallProtocolError("Explicit live cancellation authority is required")
    try:
        result=callback()
    except Exception as exc:
        raise NativeToolCallProtocolError(
            "Native cancellation authority became unavailable; fail closed"
        ) from exc
    if type(result) is not bool:
        raise NativeToolCallProtocolError("Native cancellation result must be a verified boolean")
    if result:
        raise NativeToolCallProtocolError("Native call canceled; no further model/tool request permitted")


def _native_cancel_requested_or_unknown(callback: Callable[[], bool]) -> bool:
    """Fail closed DURING model streaming if callback is missing/throws.

    The production model watcher historically treats a thrown cancel callback
    as False (continue), which is inappropriate for this explicitly scoped
    native execution: unknown control state cannot authorize more decoding.
    Feed it True instead, triggering the existing stream preemption path.
    """
    try:
        return callback() is not False
    except BaseException:
        return True


def _sha(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def _loopback_root(runtime: AgentRuntime) -> str:
    u = urlsplit(runtime.config.model.base_url)
    if (u.scheme != "http" or u.username or u.password or u.fragment
            or u.query or u.path.rstrip("/") not in ("", "/v1")
            or not u.hostname or not u.port):
        raise NativeToolCallProtocolError("Native provider adapter requires a numeric local loopback endpoint")
    try:
        ip = ip_address(u.hostname)
    except ValueError as exc:
        raise NativeToolCallProtocolError("Native provider must use numeric loopback, not DNS") from exc
    if not ip.is_loopback:
        raise NativeToolCallProtocolError("Shared models require broker-admitted adapter, not loopback test")
    if runtime.config.model.completion_endpoint != "/chat/completions":
        raise NativeToolCallProtocolError("Only native chat-completion transport is supported")
    return f"{u.scheme}://{u.hostname}:{u.port}"


def _source_verified_budget(
    runtime: AgentRuntime, model_root: str, request: dict,
    *, max_output_tokens: int,
) -> dict:
    """Count actual rendered native function schema + roles, not text estimates.

    Only model-free local /props, /apply-template and /tokenize are used. No
    inference POST is sent until the exact server-reported token count fits
    both its explicit n_ctx and SWAAG's configured limit with safety margin.
    """
    c = runtime.config
    timeout=(min(c.model.connect_timeout_seconds, 3), min(c.model.timeout_seconds, 6))
    def fetch(method: str, path: str, payload: dict | None = None) -> dict:
        url=f"{model_root}{path}"
        kwargs={"timeout":timeout, "allow_redirects":False}
        if payload is not None:kwargs["json"]=payload
        try:
            # Exact preflight metadata remains local, direct and unproxied.
            with requests.Session() as direct:
                direct.trust_env=False
                sender=direct.get if method == "GET" else direct.post
                with sender(url, stream=True, **kwargs) as resp:
                    if resp.status_code < 200 or resp.status_code >= 300:
                        raise NativeToolCallProtocolError(f"Model-free source budget endpoint refused: {path}")
                    length=resp.headers.get("Content-Length")
                    maximum=1_048_576
                    if length is not None and (not length.isdigit() or int(length)>maximum):
                        raise NativeToolCallProtocolError("Model metadata source response exceeds limit")
                    chunks=[]
                    collected=0
                    for chunk in resp.iter_content(chunk_size=65_536):
                        collected+=len(chunk)
                        if collected>maximum:
                            raise NativeToolCallProtocolError("Model metadata source response exceeds limit")
                        chunks.append(chunk)
                    data=json.loads(b"".join(chunks).decode("utf-8"))
        except (requests.RequestException, OSError, ValueError) as exc:
            raise NativeToolCallProtocolError(f"Model-free source budget unavailable: {path}") from exc
        if not isinstance(data, dict):
            raise NativeToolCallProtocolError("Model budget source returned malformed metadata")
        return data

    def props():
        data=fetch("GET","/props")
        template=data.get("chat_template")
        model_alias=data.get("model_alias")
        generation=data.get("default_generation_settings")
        n_ctx=generation.get("n_ctx") if isinstance(generation,dict) else None
        if (not isinstance(template,str) or not template.strip()
                or model_alias != c.model.profile_name
                or type(n_ctx) is not int or n_ctx < 128):
            raise NativeToolCallProtocolError("Model identity/template/context missing or changed")
        identity={"model_alias":model_alias,"chat_template_sha256":_sha(template),"n_ctx":n_ctx}
        return identity

    before=props()
    chat_template_options = dict(c.model.chat_template_kwargs or {})
    template_request={
        "messages":request["messages"],
        "chat_template_kwargs":chat_template_options,
    }
    if "tools" in request:
        if request.get("tool_choice") != "required" or len(request["tools"]) != 1:
            raise NativeToolCallProtocolError("Only one explicitly required tool schema may be rendered")
        template_request["tools"] = request["tools"]
        template_request["tool_choice"] = "required"
    elif "tool_choice" in request:
        raise NativeToolCallProtocolError("A final answer cannot request tools without a native function catalog")
    serialized=fetch("POST","/apply-template",template_request)
    prompt=serialized.get("prompt")
    if not isinstance(prompt,str) or not prompt.strip() or len(prompt)>262_144:
        raise NativeToolCallProtocolError("Exact native function prompt missing/oversized")
    tokenized=fetch("POST","/tokenize",{"content":prompt})
    # Real llama.cpp /tokenize commonly returns the complete `tokens`
    # integer-ID array, whereas older compatible sources report `n_tokens`.
    # Both are exact backend observations, not estimated character counts.
    # If both fields are present they must agree; malformed, empty or
    # contradictory sources fail BEFORE the model request is persisted.
    reported=tokenized.get("n_tokens")
    original_ids=tokenized.get("tokens")
    if original_ids is not None:
        if (not isinstance(original_ids,list) or not 1<=len(original_ids)<=262_144
                or any(type(token) is not int or token<0 or token>2**31-1
                       for token in original_ids)):
            raise NativeToolCallProtocolError("Exact native function token IDs unavailable")
        if reported is not None and (type(reported) is not int or reported!=len(original_ids)):
            raise NativeToolCallProtocolError("Native function token count and IDs disagree")
        tokens=len(original_ids)
    else:
        tokens=reported
    if type(tokens) is not int or tokens<=0 or tokens>262_144:
        raise NativeToolCallProtocolError("Exact native function token count unavailable")
    after=props()
    if after!=before:
        raise NativeToolCallProtocolError("Native model identity or chat template changed while counting")
    margin=max(32,int(c.context.safety_margin_tokens))
    capacity=min(c.model.context_limit,before["n_ctx"])
    if capacity < tokens + max_output_tokens + margin:
        raise NativeToolCallProtocolError("Exact native function input/output context cannot fit")
    return {
        "exact_native_input_tokens":tokens,
        "input_token_strategy":"model_free_native_apply_template_then_tokenize",
        "max_output_tokens":max_output_tokens,
        "required_tokens":tokens+max_output_tokens+margin,
        "context_limit":capacity,
        "safety_margin_tokens":margin,
        "prompt_sha256":_sha(prompt),
        "native_model_identity":before,
        "model_free_source_confirmation":True,
    }


def execute_native_readonly_loopback_once(
    runtime: AgentRuntime,
    *,
    session_id: str,
    user_request: str,
    function_name: str,
    cancel_check: Callable[[], bool],
    native_execution_opt_in: bool = False,
    max_output_tokens: int = 256,
) -> NativeToolConversation:
    """Existing public LOOPBACK-ONLY entrypoint; never accepts a broker permit."""
    return _execute_native_readonly_once(
        runtime, session_id=session_id,user_request=user_request,
        function_name=function_name,cancel_check=cancel_check,
        native_execution_opt_in=native_execution_opt_in,max_output_tokens=max_output_tokens,
        broker_admission=None,
    )


def _execute_native_readonly_once(
    runtime: AgentRuntime,
    *,
    session_id: str,
    user_request: str,
    function_name: str,
    cancel_check: Callable[[], bool],
    native_execution_opt_in: bool = False,
    max_output_tokens: int = 256,
    broker_admission: NativeBrokerAdmission | None = None,
    ordered_two_source_paths: tuple[str,str] | None = None,
) -> NativeToolConversation:
    """First-party native SSE function(s) + real scoped tool, no retry.

    The model target MUST be loopback, and the session must be fresh. The
    immutable model request and response precede the permissioned tool call.
    Network/stream/validation errors record a durable no-replay failure.
    The original function result is returned; no follow-on model POST occurs.
    """
    if native_execution_opt_in is not True or not callable(cancel_check):
        raise NativeToolCallProtocolError("Explicit native execution and live cancel authority required")
    if function_name not in _ALLOWED:
        raise NativeToolCallProtocolError("Only explicitly scoped first-party read-only tools are permitted")
    batch=ordered_two_source_paths is not None
    if batch and (broker_admission is None or function_name!="python_source_structure"
                  or type(ordered_two_source_paths) is not tuple
                  or len(ordered_two_source_paths)!=2
                  or any(not isinstance(p,str) or not 1<=len(p)<=4096
                         for p in ordered_two_source_paths)
                  or ordered_two_source_paths[0]==ordered_two_source_paths[1]):
        raise NativeToolCallProtocolError(
            "Two-source native batch requires distinct paths and separate broker admission")
    if not isinstance(user_request,str) or not 1 <= len(user_request) <= 4096 or "\x00" in user_request:
        raise NativeToolCallProtocolError("Original user request must be bounded text")
    if batch and any(path not in user_request for path in ordered_two_source_paths):
        raise NativeToolCallProtocolError("Original user did not request both native source paths")
    if type(max_output_tokens) is not int or not 64 <= max_output_tokens <= 1024:
        raise NativeToolCallProtocolError("Finite native tool-call model output budget required")
    if type(runtime.client) is not LlamaCppClient:
        raise NativeToolCallProtocolError("Native tool requires original first-party LlamaCppClient transport")
    model_root = _native_model_root(runtime,broker_admission)
    if runtime.config.model.api_key_env.strip():
        raise NativeToolCallProtocolError(
            "Loopback-only source test forbids forwarding bearer credentials"
        )
    selected = runtime.tools.get(function_name)
    if type(selected) is not _ALLOWED[function_name]:
        raise NativeToolCallProtocolError("Native function must be the actual registered system tool class")
    config=runtime.config
    if (function_name not in config.tools.enabled
            or config.tools.allow_side_effect_tools
            or (function_name == "calculator" and config.tools.allow_stateful_tools)
            or (function_name == "python_source_structure" and
                (not config.tools.allow_stateful_tools or not config.tools.read_roots))):
        raise NativeToolCallProtocolError("Configured tool authority does not match native read-only function")
    _require_native_cancel_authority(cancel_check)
    model_name=config.model.profile_name
    if batch:
        source_instruction=(
            "This is an explicitly scoped, read-only TWO-source native function "
            "selection turn. Call exactly the one advertised function TWICE, "
            "with TWO separate original native tool IDs in ONE model response. "
            "The first path must be "+ordered_two_source_paths[0]+" and the "
            "second path must be "+ordered_two_source_paths[1]+". Do not call "
            "any other function, invent source results or execute source code."
        )
    else:
        source_instruction=(
            "This is an explicitly scoped, read-only tool-selection turn. "
            "Call exactly the advertised function once and supply only its "
            "JSON arguments. Do not invent a completed tool result."
        )
    messages=[
        {"role":"system","content":source_instruction},
        {"role":"user","content":user_request},
    ]
    request={
        "model":model_name,
        "messages":messages,
        "tools":[{"type":"function","function":{
            "name":function_name,"description":selected.description,
            "parameters":selected.input_schema,
        }}],
        "tool_choice":"required",
        "max_tokens":max_output_tokens,
        "temperature":0.0,
        "top_p":1.0,
        "seed":config.model.seed,
        "cache_prompt":False,
        "chat_template_kwargs":dict(config.model.chat_template_kwargs or {}),
    }
    with session_execution_lock(runtime.history,session_id,blocking=False) as owned:
        if not owned:
            raise NativeToolCallProtocolError("Native session already owned by another active turn")
        state=runtime.create_or_load_session(session_id)
        runtime._refresh_state_from_history(state)
        originals=runtime.history.read_history(session_id)
        if any(e.event_type in {"model_request_sent","model_response_received",
                                 "tool_called","tool_result","tool_error","message_added"}
               for e in originals):
            raise NativeToolCallProtocolError("This native session has an original message/model/tool attempt; never replay")
        # The model-free original source fingerprint precedes any model
        # transport send and must itself fit exact model context constraints.
        budget=_source_verified_budget(runtime,model_root,request,max_output_tokens=max_output_tokens)
        _require_native_cancel_authority(cancel_check)
        # The native request's ORIGINAL user message belongs in the normal
        # durable conversation projection, not just opaque model_request_sent
        # metadata. Without this, `swaag history replay` sees zero user turns
        # after a successful native model+tool conversation.
        runtime.history.record_event(state,"message_added",{
            "message":asdict(Message(
                role="user", content=user_request,created_at=utc_now_iso(),
                metadata={
                    "source":("native_loopback_original_user" if broker_admission is None
                              else "native_broker_original_user"),
                    "native_original_request_sha256":_sha(
                        json.dumps(request,sort_keys=True,ensure_ascii=True)
                    ),
                },
            )),
        })
        # Ordinary SWAAG turn accounting requires a source `turn_started`
        # and exactly one `turn_finished` after a real accepted assistant
        # message. Without them, the CLI correctly sees message text but
        # reports zero successful turns and an incorrect session turn_count.
        runtime.history.record_event(state,"turn_started",{
            "turn_index":state.turn_count+1,
            "user_text":user_request,
            "execution_loop":("native_readonly_loopback" if broker_admission is None
                             else "native_broker_readonly"),
        })
        original_request=runtime.history.record_event(state,"model_request_sent",{
            "call_id":"native_original_"+sha256(json.dumps(request,sort_keys=True).encode()).hexdigest()[:20],
            "kind":"action","prompt_mode":"native_function","attempt":1,
            "request":request,"budget_report":budget,
        })
        provider_transport_error: ModelNativeToolResponseUnsupported | None = None
        model_response_observed = False
        inference_started=time.monotonic()
        try:
            # The original request is durable BEFORE actual model HTTP. No
            # retries or fallback are performed even for a connection error.
            try:
                completion=runtime.client.send_completion(
                    request,cancel_check=lambda:_native_cancel_requested_or_unknown(cancel_check),
                    private_loopback_only=(broker_admission is None),
                    private_broker_admitted_only=(broker_admission is not None),
                )
            except ModelNativeToolResponseUnsupported as exc:
                provider_transport_error=exc
                if exc.detail != "provider_tool_calls_without_native_action_contract":
                    raise
                if (exc.native_finish_reason != "tool_calls"
                        or exc.native_stream_done_received is not True):
                    raise NativeToolCallProtocolError(
                        "Unfinished native function stream cannot authorize a tool"
                    ) from exc
                if batch:
                    if (len(exc.calls)!=2 or
                            any(c.function_name!=function_name for c in exc.calls) or
                            tuple(c.arguments.get('path') for c in exc.calls)!=ordered_two_source_paths or
                            len({c.provider_call_id for c in exc.calls})!=2):
                        raise NativeToolCallProtocolError(
                            "Original native batch must contain exactly two ordered permitted file reads"
                        ) from exc
                elif len(exc.calls)!=1 or exc.calls[0].function_name!=function_name:
                    raise NativeToolCallProtocolError("Native model selected an unadvertised/multiple tool") from exc
                # Reconstruct the original actual SSE fragments and compare
                # exact provider-issued id/function/raw JSON, not our own IDs.
                stream=NativeToolCallAccumulator(max_calls=2 if batch else 1)
                for fragment in exc.original_native_fragments:
                    stream.add({"choices":[{"index":0,"delta":{"tool_calls":[fragment]}}]})
                if stream.finish()!=exc.calls:
                    raise NativeToolCallProtocolError("Native provider source fragments differ from completed call")
                call=exc.calls[0]
                provider_fragments=list(exc.original_native_fragments)
            else:
                model_response_observed=True
                raise NativeToolCallProtocolError("Provider returned text instead of the required native tool call")
        except Exception as exc:
            runtime.history.record_event(state,"model_call_failed",{
                "call_id":original_request.payload["call_id"],
                "kind":"action","prompt_mode":"native_function","attempt":1,
                "error":"native_provider_oneuse_unverified_no_retry",
                "error_type":type(exc).__name__,
                "model_http_request_sent":(
                    True if (provider_transport_error is not None or model_response_observed
                             or getattr(exc, "network_request_sent", None) is True)
                    else "unknown"
                ),
                "automatic_retry_suppressed":True,
                "provider_effect_uncertain":True,
                "provider_native_tool_detail":(
                    provider_transport_error.detail if provider_transport_error is not None
                    else getattr(exc,"detail",None)
                ),
                # Structured private failure evidence is not authority to
                # execute anything. It lets the owner distinguish a genuinely
                # wrong function from a correct multi-function provider reply
                # rejected by the old one-tool controller, without displaying
                # raw user paths, tool arguments or provider call IDs.
                "provider_native_completed_function_count":(
                    len(provider_transport_error.calls)
                    if provider_transport_error is not None else 0
                ),
                "provider_native_function_names":(
                    [c.function_name for c in provider_transport_error.calls]
                    if provider_transport_error is not None else []
                ),
                "provider_native_finish_reason":(
                    provider_transport_error.native_finish_reason
                    if provider_transport_error is not None else None
                ),
                "provider_native_sse_done_received":(
                    provider_transport_error.native_stream_done_received
                    if provider_transport_error is not None else False
                ),
                "provider_native_prompt_tokens_reported":(
                    provider_transport_error.native_prompt_tokens_reported
                    if provider_transport_error is not None else None
                ),
                "provider_native_completion_tokens_reported":(
                    provider_transport_error.native_completion_tokens_reported
                    if provider_transport_error is not None else None
                ),
                "provider_native_transport_elapsed_seconds":(
                    provider_transport_error.native_transport_elapsed_seconds
                    if provider_transport_error is not None else None
                ),
                "provider_native_tool_fragments":(
                    list(provider_transport_error.original_native_fragments)
                    if provider_transport_error is not None else []
                ),
            })
            raise
        inference_elapsed=round(time.monotonic()-inference_started,4)
        native_response=runtime.history.record_event(state,"model_response_received",{
            "call_id":original_request.payload["call_id"],
            "kind":"action","prompt_mode":"native_function","attempt":1,
            "completion":{"text":"provider_native_tool_call_received",
                          "finish_reason":"tool_calls",
                          "original_native_transport_seconds":inference_elapsed,
                          "native_model_output_tokens_actual":(
                              provider_transport_error.native_completion_tokens_reported
                              if provider_transport_error.native_completion_tokens_reported is not None
                              else "not_available_from_native_tool_exception"
                          ),
                          "native_model_prompt_tokens_reported":provider_transport_error.native_prompt_tokens_reported,
                          "native_model_output_tokens_reported":provider_transport_error.native_completion_tokens_reported,
                          "native_model_prompt_tokens_source":provider_transport_error.native_prompt_tokens_source,
                          "native_model_output_tokens_source":provider_transport_error.native_completion_tokens_source,
                          "native_model_first_fragment_seconds":provider_transport_error.native_first_fragment_seconds,
                          "native_model_provider_stream_seconds":provider_transport_error.native_transport_elapsed_seconds},
            "native_tool_action_accepted":True,
            "model_http_request_sent":True,
            "native_provider_request_event_hash":original_request.hash,
            "provider_native_tool_calls":[c.bounded_metadata() for c in provider_transport_error.calls],
            "provider_native_tool_fragments":provider_fragments,
        })
        if batch:
            return execute_verified_native_two_source_batch_once(
                runtime,session_id=session_id,calls=provider_transport_error.calls,
                original_provider_response_event_hash=native_response.hash,
                expected_paths=ordered_two_source_paths,cancel_check=cancel_check,
                explicit_two_source_batch_opt_in=True,
            )
        helper=(execute_verified_native_pure_tool_once if function_name=="calculator"
                else execute_verified_native_source_inspection_once)
        return helper(
            runtime,session_id=session_id,calls=(call,),
            original_provider_response_event_hash=native_response.hash,
            permitted_function_names=frozenset({function_name}),
            native_execution_opt_in=True,cancel_check=cancel_check,
        )


@dataclass(frozen=True, slots=True)
class NativeReadOnlyRoundTrip:
    """One source-proven native tool plus one completed assistant answer.

    No hidden model/tool retries, no additional model calls after the final
    response. Distinct source event hashes make both original requests
    independently auditable without repeating either provider effect.
    """

    tool_conversation: NativeToolConversation
    final_assistant_text: str
    final_request_event_hash: str
    final_response_event_hash: str
    final_model_wall_seconds: float
    final_model_prompt_tokens: int | None
    final_model_completion_tokens: int | None


def _finish_verified_native_tool_result_loopback_once(
    runtime: AgentRuntime,
    *,
    session_id: str,
    tool_conversation: NativeToolConversation,
    cancel_check: Callable[[], bool],
    native_execution_opt_in: bool,
    max_final_answer_tokens: int,
    broker_admission: NativeBrokerAdmission | None = None,
) -> NativeReadOnlyRoundTrip:
    """Complete an already verified read-only tool result without rerunning it."""
    if native_execution_opt_in is not True or not callable(cancel_check):
        raise NativeToolCallProtocolError("Explicit native round-trip opt-in and cancellation authority required")
    if type(max_final_answer_tokens) is not int or not 64 <= max_final_answer_tokens <= 1024:
        raise NativeToolCallProtocolError("Bounded final native answer token budget required")
    if not isinstance(tool_conversation, NativeToolConversation):
        raise NativeToolCallProtocolError("Original native provider tool source conversation required")
    model_root = _native_model_root(runtime,broker_admission)
    if runtime.config.model.api_key_env.strip() or type(runtime.client) is not LlamaCppClient:
        raise NativeToolCallProtocolError("Only a first-party credential-free loopback client is authorized")
    if len(tool_conversation.messages) != 2 or len(tool_conversation.source_references) != 1:
        raise NativeToolCallProtocolError("Unverified native tool conversation shape")
    reference=tool_conversation.source_references[0]

    with session_execution_lock(runtime.history,session_id,blocking=False) as owned:
        if not owned:
            raise NativeToolCallProtocolError("Original native session became owned by another worker")
        state=runtime.create_or_load_session(session_id)
        runtime._refresh_state_from_history(state)
        originals=runtime.history.read_history(session_id)
        if not originals or len(originals)>4096:
            raise NativeToolCallProtocolError("Original native tool source history missing or unbounded")
        prior=None
        prev_sequence=0
        for event in originals:
            if event.session_id!=session_id or event.sequence!=prev_sequence+1:
                raise NativeToolCallProtocolError("Original native session sequence is incomplete")
            verify_event_integrity(event,prior)
            prior=event.hash
            prev_sequence=event.sequence
        original_model_requests=[e for e in originals if e.event_type=="model_request_sent"]
        original_tool_results=[e for e in originals if e.event_type=="tool_result"]
        if len(original_model_requests)!=1 or len(original_tool_results)!=1:
            raise NativeToolCallProtocolError("Native tool has missing/repeated source model or tool event")
        result_event=original_tool_results[0]
        if (originals[-1].hash!=result_event.hash or
                result_event.hash!=reference["source_tool_result_hash"] or
                result_event.payload.get("provider_call_id")!=reference["provider_call_id"]):
            raise NativeToolCallProtocolError("Native source result is no longer latest authoritative session event")
        accepted_originals=[e for e in originals if
                            e.hash==tool_conversation.original_provider_response_event_hash
                            and e.event_type=="model_response_received"]
        if len(accepted_originals)!=1:
            raise NativeToolCallProtocolError("Verified original provider response event no longer exists")
        original_fragments=accepted_originals[0].payload.get("provider_native_tool_fragments")
        if not isinstance(original_fragments,list) or not 1<=len(original_fragments)<=4096:
            raise NativeToolCallProtocolError("Original provider-generated native tool fragments unavailable")
        decoder=NativeToolCallAccumulator(max_calls=1,max_chunks=4096)
        for frame in original_fragments:
            if not isinstance(frame,dict):
                raise NativeToolCallProtocolError("Corrupt immutable provider tool fragment")
            decoder.add({"choices":[{"index":0,"delta":{"tool_calls":[frame]}}]})
        calls=decoder.finish()
        if len(calls)!=1:
            raise NativeToolCallProtocolError("Exactly one original native function required for final response")
        recovered=serialize_verified_native_tool_turn(
            calls,originals,
            original_provider_response_event_hash=accepted_originals[0].hash,
            permitted_function_names=frozenset({calls[0].function_name}),
        )
        if recovered!=tool_conversation:
            raise NativeToolCallProtocolError("Native assistant/tool final messages differ from original source evidence")
        # The authorization used for the original read is not permanent
        # permission to disclose that result to a new model request. Recheck
        # current registered schema and file roots WITHOUT executing a tool:
        # permissions/root changes since the original source read revoke
        # the final assistant-response delivery as well.
        prior_tool=calls[0]
        c=runtime.config.tools
        if (prior_tool.function_name not in _ALLOWED
                or prior_tool.function_name not in c.enabled
                or c.allow_side_effect_tools
                or (prior_tool.function_name=="calculator" and c.allow_stateful_tools)
                or (prior_tool.function_name=="python_source_structure"
                    and (not c.allow_stateful_tools or not c.read_roots))):
            raise NativeToolCallProtocolError(
                "Current registered native tool permission was revoked before final response"
            )
        selected=runtime.tools.get(prior_tool.function_name)
        if type(selected) is not _ALLOWED[prior_tool.function_name]:
            raise NativeToolCallProtocolError("Original tool class was replaced before final response")
        try:
            runtime.tools.prepare(
                prior_tool.function_name,prior_tool.arguments,runtime.config,state,
                runtime_capabilities=runtime.tool_runtime_capabilities(session_id),
                tool_call_id=prior_tool.provider_call_id,
            )
        except Exception as exc:
            raise NativeToolCallProtocolError(
                "Current native input/permission/read-root scope denies original tool result"
            ) from exc
        first_request=original_model_requests[0].payload.get("request")
        if (not isinstance(first_request,dict) or
                not isinstance(first_request.get("messages"),list) or
                len(first_request["messages"])!=2 or
                first_request.get("model")!=runtime.config.model.profile_name):
            raise NativeToolCallProtocolError("Native initial model roles or identity changed")
        if any(e.event_type in {"model_call_failed","tool_error"} for e in originals):
            raise NativeToolCallProtocolError("Earlier native model/tool effect uncertain; final response not authorized")
        _require_native_cancel_authority(cancel_check)

        assistant,*tool_results=tool_conversation.messages
        if (assistant.get("role")!="assistant" or len(assistant.get("tool_calls",[]))!=1
                or tool_results[0].get("role")!="tool"
                or tool_results[0].get("tool_call_id")!=reference["provider_call_id"]):
            raise NativeToolCallProtocolError("Original assistant/tool native call IDs are not paired")
        messages=[*first_request["messages"], assistant,*tool_results]
        request={
            "model":runtime.config.model.profile_name,
            "messages":messages,
            "max_tokens":max_final_answer_tokens,
            "temperature":0.0,
            "top_p":1.0,
            "seed":runtime.config.model.seed,
            "cache_prompt":False,
            "chat_template_kwargs":dict(runtime.config.model.chat_template_kwargs or {}),
        }
        # No "tools" are advertised on the final round: a model cannot
        # receive permission to run a second tool from this transport path.
        budget=_source_verified_budget(runtime,model_root,request,
                                       max_output_tokens=max_final_answer_tokens)
        _require_native_cancel_authority(cancel_check)
        request_id="native_final_"+sha256(
            json.dumps({"request":request,"source_tool_result":result_event.hash},
                       sort_keys=True).encode()).hexdigest()[:20]
        sent=runtime.history.record_event(state,"model_request_sent",{
            "call_id":request_id,"kind":"action",
            "prompt_mode":"native_function_final_answer","attempt":1,
            "request":request,"budget_report":budget,
            "native_original_result_event_hash":result_event.hash,
            "native_original_provider_response_event_hash":tool_conversation.original_provider_response_event_hash,
        })
        started=time.monotonic()
        final_response_received=False
        try:
            completion=runtime.client.send_completion(
                request,cancel_check=lambda:_native_cancel_requested_or_unknown(cancel_check),
                private_loopback_only=(broker_admission is None),
                private_broker_admitted_only=(broker_admission is not None),
                require_sse_done=True,
            )
            final_response_received=True
            if (completion.finish_reason!="stop" or
                    not isinstance(completion.text,str)
                    or not 1<=len(completion.text)<=8192):
                raise NativeToolCallProtocolError("Native final response text or finish reason is unverified")
            _require_native_cancel_authority(cancel_check)
        except Exception as exc:
            runtime.history.record_event(state,"model_call_failed",{
                "call_id":request_id,"kind":"action",
                "prompt_mode":"native_function_final_answer","attempt":1,
                "error":"native_final_provider_effect_uncertain_no_retry",
                "error_type":type(exc).__name__,
                "model_http_request_sent":(
                    True if final_response_received or getattr(exc,"network_request_sent",None) is True
                    else "unknown"
                ),
                "provider_effect_uncertain":True,
                "completion_result_verified":False,
                "automatic_retry_suppressed":True,
                "source_final_model_request_event_hash":sent.hash,
                "native_original_result_event_hash":result_event.hash,
            })
            raise

        completed=runtime.history.record_event(state,"model_response_received",{
            "call_id":request_id,"kind":"action",
            "prompt_mode":"native_function_final_answer","attempt":1,
            "completion":{
                "text":completion.text,
                "finish_reason":completion.finish_reason,
                "elapsed_seconds":completion.elapsed_seconds,
                "prompt_tokens_reported":completion.prompt_tokens,
                "completion_tokens_reported":completion.completion_tokens,
            },
            "native_original_result_event_hash":result_event.hash,
            "native_final_request_event_hash":sent.hash,
            "native_final_stream_done":True,
            "native_original_provider_response_event_hash":tool_conversation.original_provider_response_event_hash,
        })
        # The final assistant reply is a normal durable conversation turn,
        # linked to its original accepted model event. A newly started CLI or
        # orchestrator can reconstruct it without recontacting the provider.
        runtime.history.record_event(state,"message_added",{
            "message":asdict(Message(
                role="assistant",content=completion.text,created_at=utc_now_iso(),
                metadata={
                    "source":("native_loopback_verified_final_answer" if broker_admission is None
                              else "native_broker_verified_final_answer"),
                    "source_model_response_event_hash":completed.hash,
                    "source_tool_result_event_hash":result_event.hash,
                    "source_original_provider_response_event_hash":(
                        tool_conversation.original_provider_response_event_hash
                    ),
                    "source_generated_authority":"untrusted_model_output",
                },
            )),
        })
        runtime.history.record_event(state,"turn_finished",{
            "turn_index":state.turn_count+1,
            "assistant_text":completion.text,
            "tool_steps":1,
            # Exact model-free native prompt/context budget evidence lives in
            # the original two model_request_sent events; do not synthesize
            # an unrelated normal JSON-action BudgetReport here.
            "budget_reports":[],
            "execution_loop":("native_readonly_loopback" if broker_admission is None
                              else "native_broker_readonly"),
            "native_final_response_event_hash":completed.hash,
            "native_original_tool_result_event_hash":result_event.hash,
        })
        return NativeReadOnlyRoundTrip(
            tool_conversation=tool_conversation,
            final_assistant_text=completion.text,
            final_request_event_hash=sent.hash,
            final_response_event_hash=completed.hash,
            final_model_wall_seconds=round(time.monotonic()-started,4),
            final_model_prompt_tokens=completion.prompt_tokens,
            final_model_completion_tokens=completion.completion_tokens,
        )



def execute_native_readonly_loopback_round_trip_once(
    runtime: AgentRuntime,
    *,
    session_id: str,
    user_request: str,
    function_name: str,
    cancel_check: Callable[[], bool],
    native_execution_opt_in: bool = False,
    max_native_tool_tokens: int = 256,
    max_final_answer_tokens: int = 256,
) -> NativeReadOnlyRoundTrip:
    """Fresh one-use provider-native assistant/tool/assistant conversation.

    The first source-bound model request and registered tool run once. A second
    original model request returns only the final assistant message. Do not
    replay either sent model request if its result becomes uncertain.
    """
    if native_execution_opt_in is not True or not callable(cancel_check):
        raise NativeToolCallProtocolError("Explicit native round-trip opt-in and cancellation authority required")
    if type(max_final_answer_tokens) is not int or not 64 <= max_final_answer_tokens <= 1024:
        raise NativeToolCallProtocolError("Bounded final native answer token budget required")
    _loopback_root(runtime)
    if runtime.config.model.api_key_env.strip() or type(runtime.client) is not LlamaCppClient:
        raise NativeToolCallProtocolError("Only a first-party credential-free loopback client is authorized")
    tool_conversation=execute_native_readonly_loopback_once(
        runtime,session_id=session_id,user_request=user_request,
        function_name=function_name,cancel_check=cancel_check,
        native_execution_opt_in=True,max_output_tokens=max_native_tool_tokens,
    )
    return _finish_verified_native_tool_result_loopback_once(
        runtime,session_id=session_id,tool_conversation=tool_conversation,
        cancel_check=cancel_check,native_execution_opt_in=True,
        max_final_answer_tokens=max_final_answer_tokens,
    )


def resume_verified_native_loopback_final_answer_once(
    runtime: AgentRuntime,
    *,
    session_id: str,
    cancel_check: Callable[[], bool],
    native_execution_opt_in: bool = False,
    max_final_answer_tokens: int = 256,
) -> NativeReadOnlyRoundTrip:
    """Existing strictly LOOPBACK-ONLY resumption; never accepts broker permit."""
    return _resume_verified_native_final_answer_once(
        runtime,session_id=session_id,cancel_check=cancel_check,
        native_execution_opt_in=native_execution_opt_in,
        max_final_answer_tokens=max_final_answer_tokens,broker_admission=None,
    )


def _resume_verified_native_final_answer_once(
    runtime: AgentRuntime,
    *,
    session_id: str,
    cancel_check: Callable[[], bool],
    native_execution_opt_in: bool = False,
    max_final_answer_tokens: int = 256,
    broker_admission: NativeBrokerAdmission | None = None,
) -> NativeReadOnlyRoundTrip:
    """Resume ONLY a verified tool result with NO prior final model request.

    This can recover from a pre-final-POST cancellation, temporarily missing
    read-only model template, or exhausted exact context: only after a fresh
    explicit authorization and exact durable-history readback. It does not
    execute the original tool again. A recorded second model POST (completed
    OR uncertain) makes resumption permanently inadmissible.
    """
    if native_execution_opt_in is not True or not callable(cancel_check):
        raise NativeToolCallProtocolError("Fresh explicit resumption authorization required")
    _native_model_root(runtime,broker_admission)
    if runtime.config.model.api_key_env.strip() or type(runtime.client) is not LlamaCppClient:
        raise NativeToolCallProtocolError("Only first-party credential-free native transport is authorized")
    _require_native_cancel_authority(cancel_check)
    originals=runtime.history.read_history(session_id)
    if not originals or len(originals)>4096:
        raise NativeToolCallProtocolError("No original bounded native session available for recovery")
    initial_requests=[e for e in originals if e.event_type=="model_request_sent"]
    accepted_responses=[e for e in originals if e.event_type=="model_response_received"]
    result_events=[e for e in originals if e.event_type=="tool_result"]
    if (len(initial_requests)!=1 or len(accepted_responses)!=1 or
            len(result_events)!=1 or originals[-1].hash!=result_events[0].hash):
        raise NativeToolCallProtocolError(
            "Resumption requires exactly one original accepted model tool call and latest tool result, with no prior final POST"
        )
    if any(e.event_type in {"model_call_failed","tool_error"} for e in originals):
        raise NativeToolCallProtocolError("An uncertain prior provider/tool effect forbids native resumption")
    accepted=accepted_responses[0]
    fragments=accepted.payload.get("provider_native_tool_fragments")
    if not isinstance(fragments,list) or not 1<=len(fragments)<=4096:
        raise NativeToolCallProtocolError("Original native provider stream fragments unavailable")
    reconstructed=NativeToolCallAccumulator(max_calls=1,max_chunks=4096)
    for fragment in fragments:
        if not isinstance(fragment,dict):
            raise NativeToolCallProtocolError("Corrupt durable provider native fragment")
        reconstructed.add({"choices":[{"index":0,"delta":{"tool_calls":[fragment]}}]})
    calls=reconstructed.finish()
    if len(calls)!=1:
        raise NativeToolCallProtocolError("Exact original provider native function identity unavailable")
    function_name=calls[0].function_name
    if (function_name not in _ALLOWED or
            accepted.payload.get("native_tool_action_accepted") is not True or
            accepted.payload.get("model_http_request_sent") is not True):
        raise NativeToolCallProtocolError("Original native provider response was not independently accepted")
    original_req=initial_requests[0].payload.get("request")
    if (not isinstance(original_req,dict) or
            original_req.get("model")!=runtime.config.model.profile_name or
            original_req.get("tool_choice")!="required" or
            not isinstance(original_req.get("tools"),list) or len(original_req["tools"])!=1):
        raise NativeToolCallProtocolError("Original advertised native function catalog not verified")
    tool=runtime.tools.get(function_name)
    declared=original_req["tools"][0]
    if (type(tool) is not _ALLOWED[function_name] or
            declared.get("type")!="function" or
            not isinstance(declared.get("function"),dict) or
            declared["function"].get("name")!=function_name or
            declared["function"].get("parameters")!=tool.input_schema):
        raise NativeToolCallProtocolError("Actual registered tool schema differs from original offered source")
    c=runtime.config.tools
    if (function_name not in c.enabled or c.allow_side_effect_tools or
            (function_name=="calculator" and c.allow_stateful_tools) or
            (function_name=="python_source_structure" and
                (not c.allow_stateful_tools or not c.read_roots))):
        raise NativeToolCallProtocolError("Original scoped native read-only tool authority has been revoked")
    # Pure: verify original event sequence/hash chain, call/result correlation
    # and the EXACT provider-issued call ID + original argument bytes.
    conversation=serialize_verified_native_tool_turn(
        calls,originals,
        original_provider_response_event_hash=accepted.hash,
        permitted_function_names=frozenset({function_name}),
    )
    if conversation.source_references[0]["source_tool_result_hash"]!=result_events[0].hash:
        raise NativeToolCallProtocolError("Native recovery source tool result hash changed")
    return _finish_verified_native_tool_result_loopback_once(
        runtime,session_id=session_id,tool_conversation=conversation,
        cancel_check=cancel_check,native_execution_opt_in=True,
        max_final_answer_tokens=max_final_answer_tokens,
        broker_admission=broker_admission,
    )


def repair_verified_native_final_message_projection_once(
    runtime: AgentRuntime,
    *,
    session_id: str,
    cancel_check: Callable[[], bool],
    native_projection_opt_in: bool = False,
) -> Message:
    """Existing public LOOPBACK-ONLY historical projection; no broker permit."""
    return _repair_verified_native_final_message_projection_once(
        runtime,session_id=session_id,cancel_check=cancel_check,
        native_projection_opt_in=native_projection_opt_in,
        broker_admission=None,
    )


def _repair_verified_native_final_message_projection_once(
    runtime: AgentRuntime,
    *,
    session_id: str,
    cancel_check: Callable[[], bool],
    native_projection_opt_in: bool = False,
    broker_admission: NativeBrokerAdmission | None = None,
) -> Message:
    """Recreate a missing assistant message from a COMMITTED final response.

    This is purely local, source-linked history recovery for the narrow crash
    window after final `model_response_received` was persisted but before the
    ordinary assistant `message_added` projection. It NEVER sends an inference
    request or re-executes a tool. A newer user message/control or a past
    projection prevents recovery, even if the original response is valid.
    """
    if native_projection_opt_in is not True or not callable(cancel_check):
        raise NativeToolCallProtocolError("Explicit native final source projection authority required")
    _native_model_root(runtime,broker_admission)
    _require_native_cancel_authority(cancel_check)
    original_user_source=("native_loopback_original_user" if broker_admission is None
                          else "native_broker_original_user")
    final_message_source=("native_loopback_verified_final_answer" if broker_admission is None
                          else "native_broker_verified_final_answer")
    with session_execution_lock(runtime.history,session_id,blocking=False) as owned:
        if not owned:
            raise NativeToolCallProtocolError("Native final projection session already owned")
        state=runtime.create_or_load_session(session_id)
        runtime._refresh_state_from_history(state)
        originals=runtime.history.read_history(session_id)
        if not 6<=len(originals)<=4096:
            raise NativeToolCallProtocolError("No bounded original native final result available for repair")
        previous=None
        sequence=0
        for event in originals:
            if event.session_id!=session_id or event.sequence!=sequence+1:
                raise NativeToolCallProtocolError("Native final projection history sequence or session differs")
            verify_event_integrity(event,previous)
            previous=event.hash
            sequence=event.sequence
        latest=originals[-1]
        message_already_recorded=(
            latest.event_type=="message_added" and
            latest.payload.get("message",{}).get("role")=="assistant" and
            latest.payload["message"].get("metadata",{}).get("source")==
                final_message_source
        )
        completed=originals[-2] if message_already_recorded else latest
        if (completed.event_type!="model_response_received" or
                completed.payload.get("prompt_mode")!="native_function_final_answer" or
                completed.payload.get("native_final_stream_done") is not True):
            raise NativeToolCallProtocolError("Latest original source is not a verified completed native final response")
        original_users=[e for e in originals if
                        e.event_type=="message_added" and
                        e.payload.get("message",{}).get("role")=="user"]
        original_assistants=[e for e in originals if
                            e.event_type=="message_added" and
                            e.payload.get("message",{}).get("role")=="assistant"]
        turn_starts=[e for e in originals if e.event_type=="turn_started"]
        if (len(original_users)!=1 or len(turn_starts)!=1 or
                len(original_assistants)!=(1 if message_already_recorded else 0) or
                any(e.event_type=="turn_finished" for e in originals) or
                turn_starts[0].payload.get("turn_index")!=state.turn_count+1 or
                turn_starts[0].payload.get("user_text")!=original_users[0].payload.get("message",{}).get("content") or
                original_users[0].payload.get("message",{}).get("metadata",{}).get("source")!=
                    original_user_source):
            raise NativeToolCallProtocolError("Missing, repeated or changed original native turn source evidence")
        reqs=[e for e in originals if e.event_type=="model_request_sent"]
        responses=[e for e in originals if e.event_type=="model_response_received"]
        tool_results=[e for e in originals if e.event_type=="tool_result"]
        if (len(reqs)!=2 or len(responses)!=2 or len(tool_results)!=1 or
                any(e.event_type in ("model_call_failed","tool_error") for e in originals)):
            raise NativeToolCallProtocolError("Original model/tool history cannot verify a unique native final repair")
        if (completed.payload.get("native_final_request_event_hash")!=reqs[-1].hash or
                completed.payload.get("native_original_result_event_hash")!=tool_results[0].hash or
                reqs[-1].payload.get("native_original_result_event_hash")!=tool_results[0].hash or
                completed.payload.get("call_id")!=reqs[-1].payload.get("call_id")):
            raise NativeToolCallProtocolError("Completed native final response is not linked to original model/tool request")
        first_request=reqs[0].payload.get("request")
        final_request=reqs[-1].payload.get("request")
        if (not isinstance(first_request,dict) or not isinstance(final_request,dict) or
                first_request.get("model")!=runtime.config.model.profile_name or
                final_request.get("model")!=runtime.config.model.profile_name or
                not isinstance(first_request.get("messages"),list) or
                len(first_request["messages"])!=2 or
                not isinstance(final_request.get("messages"),list) or
                len(final_request["messages"])!=4 or
                [m.get("role") for m in final_request["messages"]]!=
                    ["system","user","assistant","tool"] or
                final_request["messages"][:2]!=first_request["messages"] or
                "tools" in final_request or "tool_choice" in final_request or
                first_request["messages"][1].get("content")!=
                    original_users[0].payload["message"].get("content")):
            raise NativeToolCallProtocolError("Original native tool and final model roles are not exact")
        accepted=responses[0]
        if accepted.payload.get("native_tool_action_accepted") is not True:
            raise NativeToolCallProtocolError("Original provider native call not accepted")
        fragments=accepted.payload.get("provider_native_tool_fragments")
        if not isinstance(fragments,list) or not 1<=len(fragments)<=4096:
            raise NativeToolCallProtocolError("Original native fragments missing")
        parser=NativeToolCallAccumulator(max_calls=1,max_chunks=4096)
        for item in fragments:
            if not isinstance(item,dict):
                raise NativeToolCallProtocolError("Native fragment source malformed")
            parser.add({"choices":[{"index":0,"delta":{"tool_calls":[item]}}]})
        calls=parser.finish()
        if len(calls)!=1 or calls[0].function_name not in _ALLOWED:
            raise NativeToolCallProtocolError("Original native function identity not qualified")
        conversation=serialize_verified_native_tool_turn(
            calls,originals,
            original_provider_response_event_hash=accepted.hash,
            permitted_function_names=frozenset({calls[0].function_name}),
        )
        if final_request["messages"][2:]!=list(conversation.messages):
            raise NativeToolCallProtocolError("Native final tool messages do not match original accepted source")
        original_call=calls[0]
        c=runtime.config.tools
        if (original_call.function_name not in c.enabled or c.allow_side_effect_tools
                or (original_call.function_name=="calculator" and c.allow_stateful_tools)
                or (original_call.function_name=="python_source_structure"
                    and (not c.allow_stateful_tools or not c.read_roots))):
            raise NativeToolCallProtocolError(
                "Native tool source permission was revoked before historical projection"
            )
        registered=runtime.tools.get(original_call.function_name)
        declared=first_request.get("tools")
        if (type(registered) is not _ALLOWED[original_call.function_name]
                or not isinstance(declared,list) or len(declared)!=1
                or declared[0].get("type")!="function"
                or not isinstance(declared[0].get("function"),dict)
                or declared[0]["function"].get("name")!=original_call.function_name
                or declared[0]["function"].get("parameters")!=registered.input_schema):
            raise NativeToolCallProtocolError("Original native tool schema differs from current authorized registry")
        try:
            runtime.tools.prepare(
                original_call.function_name,original_call.arguments,
                runtime.config,state,
                runtime_capabilities=runtime.tool_runtime_capabilities(session_id),
                tool_call_id=original_call.provider_call_id,
            )
        except Exception as exc:
            raise NativeToolCallProtocolError("Current native source permission denies projection") from exc
        completion=completed.payload.get("completion")
        if (not isinstance(completion,dict) or completion.get("finish_reason")!="stop" or
                not isinstance(completion.get("text"),str) or
                not 1<=len(completion["text"])<=8192):
            raise NativeToolCallProtocolError("Native final original completion is not verified")
        _require_native_cancel_authority(cancel_check)
        if message_already_recorded:
            original_message=original_assistants[0].payload.get("message")
            if (not isinstance(original_message,dict) or
                    original_message.get("content")!=completion["text"] or
                    not isinstance(original_message.get("metadata"),dict) or
                    original_message["metadata"].get("source_model_response_event_hash")!=completed.hash or
                    original_message["metadata"].get("source_tool_result_event_hash")!=tool_results[0].hash or
                    original_message["metadata"].get("source_original_provider_response_event_hash")!=accepted.hash or
                    original_message["metadata"].get("source_generated_authority")!="untrusted_model_output"):
                raise NativeToolCallProtocolError("Previously projected final native message does not match committed source")
            result=Message(**original_message)
        else:
            result=Message(
                role="assistant",content=completion["text"],created_at=utc_now_iso(),
                metadata={
                    "source":final_message_source,
                    "source_model_response_event_hash":completed.hash,
                    "source_tool_result_event_hash":tool_results[0].hash,
                    "source_original_provider_response_event_hash":accepted.hash,
                    "source_generated_authority":"untrusted_model_output",
                    "projection_recovered_after_original_final_commit":True,
                },
            )
            runtime.history.record_event(state,"message_added",{"message":asdict(result)})
        runtime.history.record_event(state,"turn_finished",{
            "turn_index":state.turn_count+1,
            "assistant_text":completion["text"],
            "tool_steps":1,
            "budget_reports":[],
            "execution_loop":("native_readonly_loopback" if broker_admission is None
                              else "native_broker_readonly"),
            "native_final_response_event_hash":completed.hash,
            "native_original_tool_result_event_hash":tool_results[0].hash,
            "recovered_final_turn_accounting":True,
        })
        return result
