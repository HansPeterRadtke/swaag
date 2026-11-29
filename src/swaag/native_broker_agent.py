"""Explicit, single-use, broker-admitted private Qwen native-function adapter.

Default SWAAG agent remains JSON-action. All public loopback proof functions
remain localhost-only. This independently admitted route uses the same strict
first-party native SSE parser, registered read-only tools and source journal.
There is NO automatic retry after any original provider effect.
"""
from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
import json
import subprocess
import time

import requests

from swaag.native_loopback_agent import (
    NativeBrokerAdmission, NativeReadOnlyRoundTrip,
    _execute_native_readonly_once, _finish_verified_native_tool_result_loopback_once,
    _native_model_root, _broker_private_native_root, _require_native_cancel_authority,
    _resume_verified_native_final_answer_once,
    _repair_verified_native_final_message_projection_once,
)
from swaag.native_tool_protocol import NativeToolCallProtocolError
from swaag.model import LlamaCppClient
from swaag.runtime import AgentRuntime

_OWNER = "owner-20261128-swaag-core"
_MODEL = "qwen3-coder-30b-a3b-instruct-q4-k-m"
_BROKER_COMMAND = (
    "ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
    "-o", "ConnectTimeout=6", "raspi", "/data/bin/resource-broker", "status",
)
_EXCHANGE_COMMAND = (
    "ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
    "-o", "ConnectTimeout=6", "raspi", "/data/bin/owner-project-exchange", "status",
)
_SERVICE_NAME = _MODEL + ":14833"


def _read_direct_json(url: str, *, maximum_bytes: int = 4096) -> object:
    """No proxy, redirect, credential or arbitrary remote endpoint authority."""
    with requests.Session() as connection:
        connection.trust_env = False
        try:
            with connection.get(url,timeout=(3,5),stream=True,allow_redirects=False) as response:
                if response.status_code!=200:
                    raise NativeToolCallProtocolError("Private model metadata HTTP failure")
                if (response.headers.get("Content-Length") and
                        (not response.headers["Content-Length"].isdigit() or
                         int(response.headers["Content-Length"])>maximum_bytes)):
                    raise NativeToolCallProtocolError("Private model metadata exceeds bounded size")
                body=bytearray()
                for chunk in response.iter_content(chunk_size=4096):
                    body.extend(chunk)
                    if len(body)>maximum_bytes:
                        raise NativeToolCallProtocolError("Private model metadata exceeds bounded size")
                return json.loads(bytes(body))
        except (requests.RequestException,ValueError,UnicodeDecodeError) as exc:
            raise NativeToolCallProtocolError("Private model metadata was unavailable") from exc


def verify_shared_broker_admission(
    runtime: AgentRuntime,
    *,
    lease_id: str,
    cancel_check: Callable[[],bool],
    require_idle: bool = True,
) -> NativeBrokerAdmission:
    """Read genuine Raspi lease and Thor slot BEFORE each native model POST.

    The lease and backend idle sample are separate pieces of evidence. An
    idle slot is not an exclusive reservation against other consumers.
    """
    if (type(runtime.client) is not LlamaCppClient or
            not isinstance(lease_id,str) or not lease_id.startswith("rb_") or
            len(lease_id)>96 or any(c not in "0123456789abcdef_" for c in lease_id[3:])):
        raise NativeToolCallProtocolError("Exact owner model lease and first-party client required")
    private_root=_broker_private_native_root()
    if (runtime.config.model.profile_name!=_MODEL or
            runtime.config.model.base_url.rstrip("/") not in (private_root,private_root+"/v1") or
            runtime.config.model.max_retries!=0 or
            runtime.config.model.api_key_env.strip() or
            runtime.config.model.completion_endpoint!="/chat/completions"):
        raise NativeToolCallProtocolError("Unrecognized protected Qwen native model profile")
    _require_native_cancel_authority(cancel_check)
    try:
        result=subprocess.run(_BROKER_COMMAND,stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE,text=True,timeout=25,
                              check=False,stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as exc:
        raise NativeToolCallProtocolError("Authenticated broker control-plane unavailable; no send") from exc
    if result.returncode!=0 or len(result.stdout)>2_000_000:
        raise NativeToolCallProtocolError("Authenticated broker read failed or exceeded bounded size")
    try:
        data=json.loads(result.stdout)
        records=data["machines"]["thor"]["requests"]
    except (ValueError,KeyError,TypeError) as exc:
        raise NativeToolCallProtocolError("Broker status source does not establish current authority") from exc
    matches=[row for row in records if isinstance(row,dict) and row.get("request_id")==lease_id]
    if len(matches)!=1 or matches[0].get("owner")!=_OWNER or matches[0].get("state")!="active":
        raise NativeToolCallProtocolError("Exact current active owner broker reservation absent")
    expiry=matches[0].get("expires_at")
    needed_headroom=max(90,int(runtime.config.model.max_generation_wall_seconds)+60)
    if (type(expiry) not in (int,float) or expiry < time.time()+needed_headroom):
        raise NativeToolCallProtocolError("Broker lease lacks verified remaining generation headroom")
    # A broker reservation is NOT project registration. The independent
    # Raspi owner-project exchange must simultaneously declare the exact
    # shared resident model/lease as this active project's dependency before
    # either original provider POST. A missing or stale registration never
    # becomes implicit authority to use another consumer's model service.
    try:
        declared=subprocess.run(_EXCHANGE_COMMAND,stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE,text=True,timeout=25,
                                check=False,stdin=subprocess.DEVNULL)
    except (OSError,subprocess.SubprocessError) as exc:
        raise NativeToolCallProtocolError("Owner project dependency source unavailable; no model send") from exc
    if declared.returncode!=0 or len(declared.stdout)>2_000_000:
        raise NativeToolCallProtocolError("Owner project dependency status unavailable or excessive")
    try:
        report=json.loads(declared.stdout)["projects"][_OWNER]
        services=report["services"]
    except (ValueError,KeyError,TypeError) as exc:
        raise NativeToolCallProtocolError("Owner project dependency registration is unverified") from exc
    if not isinstance(services,list) or report.get("status")!="active":
        raise NativeToolCallProtocolError("No active owner project model dependency report")
    registered=[record for record in services if
        isinstance(record,dict) and record.get("host")=="thor"
        and record.get("name")==_SERVICE_NAME]
    if (len(registered)!=1
            or registered[0].get("criticality")!="temporary_project"
            or registered[0].get("resume_required") is not False
            or not isinstance(registered[0].get("purpose"),str)
            or lease_id not in registered[0]["purpose"]):
        raise NativeToolCallProtocolError(
            "Exact original owner project model/lease dependency not registered"
        )
    _require_native_cancel_authority(cancel_check)
    if require_idle:
        slots=_read_direct_json(private_root+"/slots")
        if (not isinstance(slots,list) or len(slots)!=1 or
                not isinstance(slots[0],dict) or
                type(slots[0].get("is_processing")) is not bool or
                slots[0]["is_processing"] is not False):
            raise NativeToolCallProtocolError("Shared Qwen inference slot is occupied or unverified; no send")
    admission=NativeBrokerAdmission(
        owner=_OWNER,lease_id=lease_id,model_alias=_MODEL,base_url=private_root,
        verified_at=datetime.now(timezone.utc).isoformat(),
    )
    _native_model_root(runtime,admission)
    return admission


def execute_native_brokered_readonly_round_trip_once(
    runtime: AgentRuntime,
    *,
    session_id: str,
    user_request: str,
    function_name: str,
    lease_id: str,
    cancel_check: Callable[[],bool],
    native_broker_execution_opt_in: bool = False,
    max_native_tool_tokens: int = 192,
    max_final_answer_tokens: int = 192,
) -> NativeReadOnlyRoundTrip:
    """Original private Qwen -> one real registered tool -> original Qwen final.

    The initial model request and tool result become durable first. If the
    fresh final admission fails, DO NOT rerun the original tool/model. The
    session remains for a separately reviewed recovery, not silent fallback.
    """
    if native_broker_execution_opt_in is not True or not callable(cancel_check):
        raise NativeToolCallProtocolError("Explicit brokered native one-use authority required")
    if function_name not in {"calculator","python_source_structure"}:
        raise NativeToolCallProtocolError("Brokered native tools limited to read-only first-party registry")
    first=verify_shared_broker_admission(runtime,lease_id=lease_id,
                                         cancel_check=cancel_check,require_idle=True)
    original=_execute_native_readonly_once(
        runtime,session_id=session_id,user_request=user_request,
        function_name=function_name,cancel_check=cancel_check,
        native_execution_opt_in=True,max_output_tokens=max_native_tool_tokens,
        broker_admission=first,
    )
    final=verify_shared_broker_admission(runtime,lease_id=lease_id,
                                         cancel_check=cancel_check,require_idle=True)
    return _finish_verified_native_tool_result_loopback_once(
        runtime,session_id=session_id,tool_conversation=original,
        cancel_check=cancel_check,native_execution_opt_in=True,
        max_final_answer_tokens=max_final_answer_tokens,broker_admission=final,
    )


def resume_verified_native_broker_final_answer_once(
    runtime: AgentRuntime,
    *,
    session_id: str,
    lease_id: str,
    cancel_check: Callable[[],bool],
    native_broker_resume_opt_in: bool = False,
    max_final_answer_tokens: int = 192,
) -> NativeReadOnlyRoundTrip:
    """Newly authorized final ONLY when original tool completed, no final POST.

    Reopen original provider ID, exact hash-linked read-only tool result and
    current source permissions; NEVER resend first model request or tool.
    An existing final model_request_sent, however uncertain, blocks resume.
    """
    if native_broker_resume_opt_in is not True or not callable(cancel_check):
        raise NativeToolCallProtocolError("Explicit separate broker native final-resume authority required")
    current=verify_shared_broker_admission(
        runtime,lease_id=lease_id,cancel_check=cancel_check,require_idle=True,
    )
    return _resume_verified_native_final_answer_once(
        runtime,session_id=session_id,cancel_check=cancel_check,
        native_execution_opt_in=True,max_final_answer_tokens=max_final_answer_tokens,
        broker_admission=current,
    )


def repair_verified_native_broker_final_message_projection_once(
    runtime: AgentRuntime,
    *,
    session_id: str,
    cancel_check: Callable[[],bool],
    native_broker_projection_opt_in: bool = False,
):
    """Local ONLY: recover an already completed broker-native final answer.

    This never opens a network connection or invokes a tool. It requires an
    exact existing native provider/tool/final model source chain, current
    registered permissions, a fresh user opt-in and the pinned private model
    profile. An expired model lease does not authorize new model effects, but
    an already accepted final answer may safely be reprojected without one.
    """
    if native_broker_projection_opt_in is not True or not callable(cancel_check):
        raise NativeToolCallProtocolError("Explicit local broker-native final projection authority required")
    # No inference POST and no provider metadata request; this only verifies
    # and reprojects already committed source events in the local HistoryStore.
    synthetic_source_identity=NativeBrokerAdmission(
        owner=_OWNER,lease_id="rb_local_projection_only_no_model_post",
        model_alias=_MODEL,base_url=_broker_private_native_root(),verified_at="local_only",
    )
    return _repair_verified_native_final_message_projection_once(
        runtime,session_id=session_id,cancel_check=cancel_check,
        native_projection_opt_in=True,broker_admission=synthetic_source_identity,
    )
