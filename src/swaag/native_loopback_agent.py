"""Default-off source-verified native function exchange on LOOPBACK only.

This is the first end-to-end native provider-SSE -> permissioned SWAAG tool
transaction, using the real LlamaCppClient stream parser and HistoryStore.
It intentionally rejects nonloopback model endpoints: shared resident models
require a separately admitted, broker-tracked production adapter and distinct
real-model acceptance. The normal JSON-action agent is never changed.
"""
from __future__ import annotations

from collections.abc import Callable
from hashlib import sha256
from ipaddress import ip_address
import json
import time
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import requests

from swaag.model import (
    LlamaCppClient, ModelBackendSlotAdmissionError,
    ModelNativeToolResponseUnsupported,
)
from swaag.native_tool_protocol import NativeToolCallAccumulator
from swaag.native_tool_messages import NativeToolConversation
from swaag.native_pure_dispatch import (
    execute_verified_native_pure_tool_once,
    execute_verified_native_source_inspection_once,
)
from swaag.session_lock import session_execution_lock
from swaag.tools.builtin import CalculatorTool, PythonSourceStructureTool
from swaag.native_tool_protocol import NativeToolCallProtocolError

if TYPE_CHECKING:
    from swaag.runtime import AgentRuntime


_ALLOWED = {"calculator": CalculatorTool, "python_source_structure": PythonSourceStructureTool}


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
    serialized=fetch("POST","/apply-template",{
        "messages":request["messages"],"tools":request["tools"],
        "tool_choice":"required", "chat_template_kwargs":chat_template_options,
    })
    prompt=serialized.get("prompt")
    if not isinstance(prompt,str) or not prompt.strip() or len(prompt)>262_144:
        raise NativeToolCallProtocolError("Exact native function prompt missing/oversized")
    tokenized=fetch("POST","/tokenize",{"content":prompt})
    tokens=tokenized.get("n_tokens")
    if type(tokens) is not int or tokens <=0:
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
    """One first-party native SSE function + real scoped tool, with no retry.

    The model target MUST be loopback, and the session must be fresh. The
    immutable model request and response precede the permissioned tool call.
    Network/stream/validation errors record a durable no-replay failure.
    The original function result is returned; no follow-on model POST occurs.
    """
    if native_execution_opt_in is not True or not callable(cancel_check):
        raise NativeToolCallProtocolError("Explicit native execution and live cancel authority required")
    if function_name not in _ALLOWED:
        raise NativeToolCallProtocolError("Only explicitly scoped first-party read-only tools are permitted")
    if not isinstance(user_request,str) or not 1 <= len(user_request) <= 4096 or "\x00" in user_request:
        raise NativeToolCallProtocolError("Original user request must be bounded text")
    if type(max_output_tokens) is not int or not 64 <= max_output_tokens <= 1024:
        raise NativeToolCallProtocolError("Finite native tool-call model output budget required")
    if type(runtime.client) is not LlamaCppClient:
        raise NativeToolCallProtocolError("Native tool requires original first-party LlamaCppClient transport")
    model_root = _loopback_root(runtime)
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
    if cancel_check() is not False:
        raise NativeToolCallProtocolError("Native call canceled or cancellation state unknown")
    model_name=config.model.profile_name
    messages=[
        {"role":"system","content":(
            "This is an explicitly scoped, read-only tool-selection turn. "
            "Call exactly the advertised function once and supply only its "
            "JSON arguments. Do not invent a completed tool result."
        )},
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
        if any(e.event_type in {"model_request_sent","model_response_received","tool_called","tool_result","tool_error"} for e in originals):
            raise NativeToolCallProtocolError("This native session has an original model/tool attempt; never replay")
        # The model-free original source fingerprint precedes any model
        # transport send and must itself fit exact model context constraints.
        budget=_source_verified_budget(runtime,model_root,request,max_output_tokens=max_output_tokens)
        if cancel_check() is not False:
            raise NativeToolCallProtocolError("Native call canceled before model dispatch")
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
                    request,cancel_check=cancel_check,private_loopback_only=True,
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
                if len(exc.calls)!=1 or exc.calls[0].function_name!=function_name:
                    raise NativeToolCallProtocolError("Native model selected an unadvertised/multiple tool") from exc
                # Reconstruct the original actual SSE fragments and compare
                # exact provider-issued id/function/raw JSON, not our own IDs.
                stream=NativeToolCallAccumulator()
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
                          "native_model_output_tokens_actual":"not_available_from_native_tool_exception"},
            "native_tool_action_accepted":True,
            "model_http_request_sent":True,
            "native_provider_request_event_hash":original_request.hash,
            "provider_native_tool_calls":[call.bounded_metadata()],
            "provider_native_tool_fragments":provider_fragments,
        })
        helper=(execute_verified_native_pure_tool_once if function_name=="calculator"
                else execute_verified_native_source_inspection_once)
        return helper(
            runtime,session_id=session_id,calls=(call,),
            original_provider_response_event_hash=native_response.hash,
            permitted_function_names=frozenset({function_name}),
            native_execution_opt_in=True,cancel_check=cancel_check,
        )
