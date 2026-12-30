from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
import ipaddress
import json
import math
import os
from urllib.parse import urlparse
import time
import threading
from pathlib import Path
from typing import Any, Callable, Iterator, Protocol

import requests

from swaag.supervision import BackendActivityMonitor, llama_slot_activity, vllm_metrics_activity
from swaag.native_tool_protocol import (
    NativeToolCallAccumulator,
    NativeToolCallEvidence,
    NativeToolCallProtocolError,
)
from swaag.stream_transport import NativeCompletionResponse
from swaag.config import AgentConfig
from swaag.schema_portability import PortableSchemaError, assert_portable_json_schema
from swaag.preemption import ModelCallPreempted
from swaag.telemetry import inject_trace_context
from swaag.tokens import ConservativeEstimator, CountResult, validated_token_count
from swaag.types import BudgetReport, CompletionResult, ContractSpec
from swaag.utils import sha256_text, stable_json_dumps


class ModelClientError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class MetadataControlObservation:
    """Bounded local evidence; not the hidden RPC reply or inference outcome."""

    failure_kind: str
    transport_elapsed_seconds: float
    control_phase: str | None = None

    def __post_init__(self) -> None:
        if self.control_phase is not None and (
                type(self.control_phase) is not str or self.control_phase not in {
                    "binding_before_credential", "credential_issuance", "binding_after_credential",
                }):
            raise ValueError("Invalid metadata control phase")
        if type(self.failure_kind) is not str or self.failure_kind not in {
            "subprocess_timeout", "response_json_invalid", "response_encoding_invalid",
            "os_error", "subprocess_error", "value_or_type_error", "unclassified",
        }:
            raise ValueError("Invalid metadata control failure kind")
        if (type(self.transport_elapsed_seconds) not in (int, float)
                or not math.isfinite(self.transport_elapsed_seconds)
                or self.transport_elapsed_seconds < 0):
            raise ValueError("Invalid metadata control elapsed time")


class ModelQ4MetadataError(ModelClientError):
    """Sanitized failure of a booked metadata operation, not a generation verdict.

    No raw response body, private authorization, exception text or transport
    command is included. This does not classify any earlier generation's effect.
    """
    def __init__(self, *, method: str, path: str, reason_code: str,
                 http_status: int | None = None,
                 control_observation: MetadataControlObservation | None = None) -> None:
        if control_observation is not None and (
            reason_code != "control_unverified"
            or type(control_observation) is not MetadataControlObservation
        ):
            raise ValueError("Unexpected metadata control observation")
        self.control_observation = control_observation
        self.method = method
        self.path = path
        self.reason_code = reason_code
        self.http_status = http_status
        status = f"; HTTP {http_status}" if http_status is not None else ""
        super().__init__(f"Booked Q4 metadata {method} {path} failed: {reason_code}{status}")


class ModelQ4UsageError(ModelClientError):
    """Completed booked response rejected before any semantic action.

    A received response is not an uncertain delivery, but its accounting is
    unverified. Keep the actual result for the private failure journal; never
    authorize or automatically regenerate its proposed action.
    """
    network_request_sent = True

    def __init__(self, reason_code: str, completion: CompletionResult) -> None:
        self.reason_code = reason_code
        self.completion = completion
        super().__init__(f"Booked Q4 response usage rejected: {reason_code}")


def validate_booked_completion_usage(completion: CompletionResult, report: BudgetReport) -> None:
    """Compare final provider usage to the exact admitted chat budget.

    The booked chat route requests aggregate usage. A streamed event count
    is not a token count, and a missing provider field must not silently be
    replaced by it. This check is deliberately limited to the enrolled Q4
    controller; other provider accounting dialects are unchanged.
    """
    def reject(reason: str) -> None:
        raise ModelQ4UsageError(reason, completion)

    usage = completion.raw_response.get("usage")
    if not isinstance(usage, dict):
        reject("usage_prompt_count_invalid")
    prompt = usage.get("prompt_tokens")
    generated = usage.get("completion_tokens")
    if type(prompt) is not int or prompt <= 0:
        reject("usage_prompt_count_invalid")
    if type(generated) is not int or generated <= 0:
        reject("usage_completion_count_invalid")
    if (type(completion.prompt_tokens) is not int or completion.prompt_tokens != prompt
            or type(completion.completion_tokens) is not int or completion.completion_tokens != generated):
        reject("usage_normalized_count_conflict")
    if "total_tokens" in usage and (
        type(usage["total_tokens"]) is not int or usage["total_tokens"] != prompt + generated
    ):
        reject("usage_total_count_conflict")
    if not report.exact or not report.fits:
        reject("usage_admitted_budget_unverified")
    if prompt != report.input_tokens:
        reject("usage_prompt_count_mismatch")
    if (generated > report.reserved_response_tokens
            or prompt + generated + report.safety_margin_tokens > report.context_limit):
        reject("usage_completion_budget_exceeded")


@dataclass(frozen=True, slots=True)
class BookedGenerationTransportObservation:
    """Local milestones, not provider receipt, execution, or retry authority.

    Times use the stream's monotonic clock, beginning at its construction.
    Missing observations remain None. No credentials, headers, body content,
    arbitrary exception strings, or hidden helper subprocess output are kept.
    """

    elapsed_seconds: float
    helper_started_seconds: float | None = None
    connection_factory_seconds: float | None = None
    request_started_seconds: float | None = None
    connect_started_seconds: float | None = None
    connect_returned_seconds: float | None = None
    request_returned_seconds: float | None = None
    response_wait_started_seconds: float | None = None
    headers_seconds: float | None = None
    helper_response_seconds: float | None = None
    http_status: int | None = None
    failure_kind: str | None = None
    control_failure_kind: str | None = None
    control_phase: str | None = None

    def __post_init__(self):
        if (type(self.elapsed_seconds) not in (int, float)
                or not math.isfinite(self.elapsed_seconds)
                or self.elapsed_seconds < 0):
            raise ValueError("Invalid booked transport elapsed time")
        phases = (
            self.helper_started_seconds, self.connection_factory_seconds,
            self.request_started_seconds, self.connect_started_seconds,
            self.connect_returned_seconds, self.request_returned_seconds,
            self.response_wait_started_seconds, self.headers_seconds,
            self.helper_response_seconds,
        )
        observed = [value for value in phases if value is not None]
        if (any(type(value) not in (int, float) or not math.isfinite(value)
                or not 0 <= value <= self.elapsed_seconds for value in observed)
                or observed != sorted(observed)):
            raise ValueError("Invalid booked transport phase order or time")
        if observed and self.helper_started_seconds is None:
            raise ValueError("Booked transport observation lacks helper start")
        if any(value is not None for value in phases[1:8]) and (
                self.connection_factory_seconds is None):
            raise ValueError("Booked transport connection phase lacks factory evidence")
        for later, earlier in (
            (self.connect_returned_seconds, self.connect_started_seconds),
            (self.request_returned_seconds, self.request_started_seconds),
            (self.response_wait_started_seconds, self.request_returned_seconds),
            (self.headers_seconds, self.response_wait_started_seconds),
        ):
            if later is not None and earlier is None:
                raise ValueError("Booked transport observation lacks preceding phase")
        if self.http_status is not None and (
                type(self.http_status) is not int or not 100 <= self.http_status <= 599
                or (self.headers_seconds is None and self.helper_response_seconds is None)):
            raise ValueError("Invalid booked transport HTTP status")
        if self.failure_kind is not None and (
                type(self.failure_kind) is not str or self.failure_kind not in {
                    "active_booking_required", "service_credential_unverified",
                    "local_control_no_new_privileges", "control_unverified",
                    "unsupported_service_request", "booking_binding_unverified",
                    "active_booking_unverified", "booking_scope_unverified",
                    "booking_result_unverified", "control_packet_too_large",
                    "service_http_refused", "service_response_unverified",
                    "transport_name_resolution", "transport_timeout",
                    "transport_connection_refused", "transport_unreachable",
                    "transport_connection_interrupted", "transport_protocol_unverified",
                    "other_unverified",
                }):
            raise ValueError("Invalid booked transport failure kind")
        if (self.control_failure_kind is not None) != (self.failure_kind == "control_unverified"):
            raise ValueError("Unexpected booked transport control failure kind")
        if self.control_phase is not None and self.control_failure_kind is None:
            raise ValueError("Unexpected booked transport control phase")
        if self.control_failure_kind is not None:
            MetadataControlObservation(self.control_failure_kind, self.elapsed_seconds,
                                       control_phase=self.control_phase)


def booked_transport_failure_fields(error: BaseException) -> dict[str, Any]:
    """Only our typed local observations may enter the failure journal."""
    result = {}
    for attribute, key in (
        ("transport_observation", "booked_transport_observation"),
        ("transport_at_deadline", "booked_transport_at_deadline"),
    ):
        observation = getattr(error, attribute, None)
        if type(observation) is BookedGenerationTransportObservation:
            result[key] = asdict(observation)
    return result


class ModelInferenceEffectUncertainError(ModelClientError):
    """Typed no-replay error for a failed inference effect with unknown status.

    Distinguish a lower-level ValueError from a model *output validation*
    error: an outer semantic recovery loop may legitimately regenerate a
    completed-but-invalid JSON answer, but must never regenerate a model
    request whose original streamed/provider effect is uncertain.
    """
    network_request_sent = "unknown"

    def __init__(self, message: str, *,
                 transport_observation: BookedGenerationTransportObservation | None = None):
        super().__init__(message)
        self.transport_observation = transport_observation


class ModelStreamProtocolError(ModelClientError):
    """Provider response began but failed to produce a valid committed stream.

    A malformed event, provider stream error or missing completion content is
    NOT proof that the original model request was never received. It is a
    known post-send effect boundary, never an automatic semantic retry.
    """
    network_request_sent = True

    def __init__(self, message: str, *,
                 transport_observation: BookedGenerationTransportObservation | None = None):
        super().__init__(message)
        self.transport_observation = transport_observation


@dataclass(frozen=True, slots=True)
class GenerationDeadlineObservation:
    """Local observations, not proof of provider-side completion or slot release."""

    configured_seconds: float
    deadline_observed_seconds: float
    failure_elapsed_seconds: float
    response_headers_observed: bool
    content_fragments_observed: int
    first_content_seconds: float | None
    first_native_fragment_seconds: float | None
    backend_prompt_tokens_observed: int | None
    backend_completion_tokens_observed: int | None
    stream_terminator_observed: bool


class ModelGenerationWallTimeout(requests.ReadTimeout):
    """A generation attempt reached its absolute deadline.

    A deadline can expire while the admitted transport is still opening.
    Missing response headers do not establish whether the HTTP request was
    sent. Even a received response may be incomplete; neither case permits
    automatic replay or proves service unavailability.
    """

    def __init__(self, message: str, *, observation: GenerationDeadlineObservation | None = None,
                 transport_observation: BookedGenerationTransportObservation | None = None,
                 transport_at_deadline: BookedGenerationTransportObservation | None = None):
        super().__init__(message)
        self.observation = observation
        self.transport_observation = transport_observation
        self.transport_at_deadline = transport_at_deadline
        # Older callers explicitly use this exception for a known sent
        # request. Actual transport failures provide their local observation.
        self.network_request_sent = (
            True if observation is None or observation.response_headers_observed
            else "unknown"
        )


class ModelNativeToolResponseUnsupported(ModelClientError):
    """Provider-issued native tool calls require a negotiated, durable adapter.

    This request already reached the provider; no server-generated tool call
    is ever authorized merely by matching a name from free-text JSON. The
    original provider IDs and *exact* arguments may be persisted privately
    for source evidence, without dispatching tools or retrying the call.
    """
    network_request_sent = True

    def __init__(
        self,
        *,
        calls: tuple[NativeToolCallEvidence, ...] = (),
        detail: str = "native_provider_tool_calls_without_authorized_adapter",
    ) -> None:
        super().__init__(
            "Provider-native function call response is not enabled by this "
            "JSON-schema action protocol; no tool was dispatched"
        )
        self.calls = calls
        self.detail = detail
        self.original_native_fragments: tuple[dict[str, Any], ...] = ()
        # Source transport evidence, NOT a claim of executed tool authority.
        self.native_finish_reason: str | None = None
        self.native_stream_done_received: bool = False
        self.native_prompt_tokens_reported: int | None = None
        self.native_completion_tokens_reported: int | None = None
        self.native_first_fragment_seconds: float | None = None
        self.native_transport_elapsed_seconds: float | None = None
        self.native_prompt_tokens_source: str | None = None
        self.native_completion_tokens_source: str | None = None


class ModelBackendSlotAdmissionError(ModelClientError):
    """Verified bounded pre-dispatch refusal; no model HTTP request was sent.

    Unlike a timeout after POST this has an independently known effect boundary.
    Never automatically retry a rejected admission or infer that the server
    accepted a request. A later fresh task may be authorized separately.
    """
    network_request_sent = False



def _tokenizer_response_count(
    payload: Any, *, count_field: str, token_fields: tuple[str, ...],
    has_content: bool,
) -> int:
    """Validate counts from the documented tokenizer response dialect."""
    if not isinstance(payload, dict):
        raise ModelClientError("Tokenizer response must be an object")
    if count_field in payload:
        value = payload[count_field]
    else:
        tokens = next((payload[key] for key in token_fields if key in payload), None)
        if not isinstance(tokens, list) or any(
            not isinstance(token, int) or isinstance(token, bool) or token < 0
            for token in tokens
        ):
            raise ModelClientError("Tokenizer response lacks valid token IDs")
        value = len(tokens)
    try:
        return validated_token_count(value, has_content=has_content)
    except ValueError as exc:
        raise ModelClientError(str(exc)) from exc


def _booked_tokenizer_response_count(payload: Any, *, has_content: bool) -> int:
    """Validate all supplied count and token-ID fields on the booked Q4 route.

    A redundant count is not allowed to hide invalid IDs or disagree with the
    actual list. Other providers retain their existing response dialects.
    """
    def fail(reason: str) -> ModelQ4MetadataError:
        return ModelQ4MetadataError(method="POST", path="/tokenize", reason_code=reason)

    if not isinstance(payload, dict):
        raise fail("metadata_tokenizer_invalid")
    counts: list[int] = []
    ids: list[int] | None = None
    if "n_tokens" in payload:
        try:
            counts.append(validated_token_count(payload["n_tokens"], has_content=has_content))
        except ValueError:
            raise fail("metadata_token_count_invalid") from None
    for field in ("tokens", "token_ids"):
        if field not in payload:
            continue
        value = payload[field]
        if not isinstance(value, list) or any(type(token) is not int or token < 0 for token in value):
            raise fail("metadata_token_ids_invalid")
        if counts and len(value) != counts[0]:
            raise fail("metadata_token_count_conflict")
        try:
            counts.append(validated_token_count(len(value), has_content=has_content))
        except ValueError:
            raise fail("metadata_token_count_invalid") from None
        if ids is not None and value != ids:
            raise fail("metadata_token_ids_conflict")
        ids = value
    if not counts:
        raise fail("metadata_token_count_invalid")
    return counts[0]


class ModelClient(Protocol):
    def health(self) -> dict[str, Any]: ...

    def tokenize(self, text: str) -> int: ...

    def resolve_contract(
        self,
        contract: ContractSpec,
        *,
        kind: str,
        prompt: str,
        max_tokens: int,
    ) -> tuple[ContractSpec, Any]: ...

    def build_completion_request(
        self,
        prompt: str,
        *,
        max_tokens: int,
        contract: ContractSpec,
        **kwargs: Any,
    ) -> dict[str, Any]: ...

    def send_completion(
        self,
        payload: dict[str, Any],
        **kwargs: Any,
    ) -> CompletionResult: ...


def model_service_unavailable(error: BaseException) -> bool:
    """Classify transport-specific temporary model-service failures for neutral callers."""
    if isinstance(error, ModelGenerationWallTimeout):
        # A healthy server can still run out this absolute request deadline;
        # it is not evidence of unavailability or proof a retry is safe.
        return False
    if isinstance(error, (requests.ConnectionError, requests.Timeout)):
        return True
    if isinstance(error, requests.HTTPError):
        response = getattr(error, "response", None)
        return response is not None and getattr(response, "status_code", None) in {
            502,
            503,
            504,
        }
    return False


def model_inference_transport_effect_uncertain(error: BaseException) -> bool:
    """Whether a failed INFERENCE send may already have reached its provider.

    Read-only model metadata/tokenizer discovery may safely retry generic
    transport failures, but a model-completion POST is a distinct, potentially
    effectful operation: a read timeout, lost socket, proxy HTTP status or
    incomplete stream does not prove the server never began generation.
    The one standard requests ConnectTimeout explicitly occurs before the
    connection is established; it can retain the existing bounded retry.
    A known pre-send native slot admission refusal is handled separately by
    the owning controller. No uncertain inference request may be replayed.
    """
    if isinstance(error, (requests.ConnectTimeout, ModelBackendSlotAdmissionError)):
        return False
    # This classifier is called after the write-ahead dispatch boundary.
    # An unexpected client/decoder/callback exception is no proof that a
    # request was never sent. Only the explicit pre-send exceptions above
    # are eligible for the controller's separate bounded recovery paths.
    return isinstance(error, Exception) or getattr(error, "network_request_sent", None) is True


class ModelHTTPError(requests.HTTPError):
    """HTTP completion failure retaining the provider's exact response body."""

    def __init__(
        self,
        message: str,
        *,
        response_body: str,
        request: Any = None,
        response: Any = None,
    ):
        super().__init__(message, request=request, response=response)
        self.response_body = response_body


@dataclass(slots=True)
class CompletionRequestPolicy:
    profile_name: str
    structured_output_mode: str
    effective_contract_mode: str
    effective_timeout_seconds: int
    progress_poll_seconds: float


def uses_chat_completions_transport(base_url: str, completion_endpoint: str) -> bool:
    base = base_url.rstrip("/").lower()
    endpoint = completion_endpoint.rstrip("/").lower()
    return (
        endpoint.endswith("/chat/completions")
        or "openrouter.ai" in base
        or base.endswith("/v1")
    )


def completion_url(base_url: str, completion_endpoint: str) -> str:
    base = base_url.rstrip("/")
    endpoint = completion_endpoint
    if uses_chat_completions_transport(base_url, completion_endpoint) and completion_endpoint.rstrip("/") == "/completion":
        endpoint = "/chat/completions"
    if not endpoint.startswith("/"):
        endpoint = f"/{endpoint}"
    return f"{base}{endpoint}"


def stable_llama_server_properties(props: dict[str, Any]) -> dict[str, Any]:
    """Select output-affecting /props fields and exclude runtime-instance noise."""
    generation = props.get("default_generation_settings")
    return {
        "model_alias": props.get("model_alias"),
        "model_path": props.get("model_path"),
        "model_ftype": props.get("model_ftype"),
        "default_generation_settings": (
            generation if isinstance(generation, dict) else {}
        ),
        "chat_template_sha256": sha256_text(str(props.get("chat_template", ""))),
        "chat_template_caps": props.get("chat_template_caps"),
        "bos_token": props.get("bos_token"),
        "eos_token": props.get("eos_token"),
        "modalities": props.get("modalities"),
        "build_info": props.get("build_info"),
    }


def stable_openai_model_metadata(model: dict[str, Any]) -> dict[str, Any]:
    """Keep model/protocol facts while excluding prices and request-time noise."""
    top_provider = model.get("top_provider")
    return {
        "id": model.get("id"),
        "canonical_slug": model.get("canonical_slug"),
        "owned_by": model.get("owned_by"),
        "root": model.get("root"),
        "parent": model.get("parent"),
        "context_length": model.get("context_length"),
        "context_window": model.get("context_window"),
        "max_context_length": model.get("max_context_length"),
        "max_model_len": model.get("max_model_len"),
        "max_position_embeddings": model.get("max_position_embeddings"),
        "architecture": model.get("architecture"),
        "default_parameters": model.get("default_parameters"),
        "supported_parameters": model.get("supported_parameters"),
        "top_provider": (
            {
                "context_length": top_provider.get("context_length"),
                "max_completion_tokens": top_provider.get("max_completion_tokens"),
            }
            if isinstance(top_provider, dict)
            else None
        ),
        "shutdown_date": model.get("shutdown_date"),
        "expiration_date": model.get("expiration_date"),
    }


@dataclass(frozen=True, slots=True)
class _BookedPromptObservation:
    protocol_sha256: str
    context_limit: int
    input_tokens: int
    wire_messages_sha256: str
    template_options_sha256: str


@dataclass(slots=True)
class LlamaCppClient:
    config: AgentConfig
    _remote_prompt_tokens: dict[str, int] = field(default_factory=dict, init=False)
    _booked_prompt_observations: dict[str, _BookedPromptObservation] = field(
        default_factory=dict, init=False, repr=False)
    # Last booked metadata snapshot that passed a fresh dispatch-time control
    # check. Subsequent turns may compile from it; dispatch revalidates fresh.
    _booked_protocol_snapshot: dict[str, str] | None = field(default=None, init=False, repr=False)
    _booked_prompt_lock: Any = field(default_factory=threading.RLock, init=False, repr=False)
    _backend_monitor: BackendActivityMonitor | None = field(default=None, init=False)
    _backend_monitor_lock: Any = field(default_factory=threading.Lock, init=False)
    _tokenization_transport: Any = field(default_factory=threading.local, init=False, repr=False)
    # Explicit operator-bound, process-local admission for shared model trials.
    # Not a persisted capability or a change to default model transport.
    before_completion_dispatch: Callable[[Callable[[], bool] | None], None] | None = field(
        default=None, init=False, repr=False, compare=False,
    )

    booked_transport: Any = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        # The opt-in process scope covers derived orchestrator/worker runtimes.
        # Ordinary SWAAG and Voice clients retain their prior transport.
        from swaag.core_q4 import current_transport
        scoped = current_transport()
        if scoped is not None:
            if self.booked_transport is not None and self.booked_transport is not scoped:
                raise ModelClientError("Conflicting core model booking transport")
            self.booked_transport = scoped
        if self.booked_transport is not None:
            self.booked_transport.validate_config(self.config)
        elif self.config.model.core_q4_required:
            raise ModelBackendSlotAdmissionError("Core Q4 profile requires the enrolled booking entrypoint")

    def _get(self, url, **kwargs):
        if self.booked_transport is not None:
            return self.booked_transport.request(self.config, "GET", url, **kwargs)
        return requests.get(url, **kwargs)

    def _post(self, url, **kwargs):
        if self.booked_transport is not None:
            return self.booked_transport.request(self.config, "POST", url, **kwargs)
        return requests.post(url, **kwargs)

    def _check_completion_dispatch_admission(self, cancel_check: Callable[[], bool] | None) -> None:
        guard = self.before_completion_dispatch
        if guard is None:
            return
        try:
            guard(cancel_check)
        except ModelBackendSlotAdmissionError:
            raise
        except Exception as exc:
            # This callback runs before any provider POST. Unknown control-plane
            # failure is a definitive no-send, not retryable inference failure.
            raise ModelBackendSlotAdmissionError(
                "Explicit shared-model dispatch admission refused; model HTTP request was NOT sent"
            ) from exc

    def backend_activity(self) -> dict[str, Any]:
        if self.booked_transport is not None:
            # /slots and aggregate telemetry are not an enrolled request route.
            return {"supported": False, "state": "unsupported",
                    "source": "named_booking_no_aggregate_telemetry",
                    "service_availability": "unknown"}
        provider = self.config.model.provider_name.strip().lower()
        # An OpenAI-compatible /v1/chat/completions transport does not turn a
        # known llama.cpp server into an opaque provider. Its native /slots
        # telemetry lives next to /v1, not under /v1/slots. Retain any proxy
        # path prefix rather than assuming the service is at the URL origin.
        if provider in {"llama.cpp", "llama_cpp", "llamacpp"}:
            base = self._base
            slots_base = base[:-3] if base.lower().endswith("/v1") else base
        elif self._uses_chat_transport:
            parsed = urlparse(self._base)
            local = parsed.hostname in {"127.0.0.1", "localhost", "::1"}
            if provider not in {"vllm", "vllm-openai", "vllm_openai"} or not local:
                return {"supported": False, "state": "unsupported",
                        "source": "provider_without_activity_adapter",
                        "service_availability": "unknown"}
            metrics_url = f"{parsed.scheme}://{parsed.netloc}/metrics"
            response = self._get(metrics_url, timeout=(2.0, 2.0), **self._request_headers_kwargs())
            try:
                response.raise_for_status()
                return vllm_metrics_activity(response.text)
            finally:
                response.close()
        else:
            slots_base = self._base
        response = self._get(f"{slots_base}/slots", timeout=(2.0, 2.0), **self._request_headers_kwargs())
        try:
            response.raise_for_status()
            return llama_slot_activity(response.json())
        finally:
            response.close()

    def activity_monitor(self) -> BackendActivityMonitor:
        with self._backend_monitor_lock:
            if self._backend_monitor is None:
                self._backend_monitor = BackendActivityMonitor(self.backend_activity)
            return self._backend_monitor


    @property
    def _base(self) -> str:
        return self.config.model.base_url.rstrip("/")

    @property
    def _uses_chat_transport(self) -> bool:
        return uses_chat_completions_transport(
            self.config.model.base_url,
            self.config.model.completion_endpoint,
        )

    @property
    def _is_openrouter(self) -> bool:
        return "openrouter.ai" in self._base.lower()

    def _authorization_headers(self) -> dict[str, str]:
        env_name = self.config.model.api_key_env.strip()
        if not env_name:
            return {}
        token = os.environ.get(env_name, "").strip()
        if not token:
            raise ModelClientError(
                f"Configured model bearer-token environment variable {env_name!r} is empty"
            )
        return {"Authorization": f"Bearer {token}"}

    def _request_headers_kwargs(self) -> dict[str, dict[str, str]]:
        headers = inject_trace_context(self._authorization_headers())
        return {"headers": headers} if headers else {}

    def _remote_models_payload(self) -> dict[str, Any]:
        response = self._get(
            f"{self._base}/models",
            timeout=(
                self.config.model.connect_timeout_seconds,
                min(self.config.model.timeout_seconds, 15),
            ),
            **self._request_headers_kwargs(),
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
            if self.booked_transport is not None:
                raise ModelQ4MetadataError(method="GET", path="/v1/models",
                                           reason_code="metadata_model_catalog_invalid")
            raise ModelClientError(f"Unexpected OpenAI models response: {payload!r}")
        return payload

    def _remote_model(self) -> dict[str, Any]:
        models = [
            item
            for item in self._remote_models_payload()["data"]
            if isinstance(item, dict) and isinstance(item.get("id"), str)
        ]
        configured = self.config.model.profile_name.strip()
        matches = [item for item in models if item.get("id") == configured]
        if len(matches) == 1:
            return matches[0]
        if self.booked_transport is not None:
            raise ModelQ4MetadataError(method="GET", path="/v1/models",
                                       reason_code="metadata_model_alias_unverified")
        available = sorted(str(item["id"]) for item in models)
        raise ModelClientError(
            "Configured model profile is not uniquely available from GET /models: "
            f"configured={configured!r} available={available!r}"
        )

    @staticmethod
    def _remote_context_from_model(model: dict[str, Any]) -> tuple[int, str] | None:
        candidates: list[tuple[str, Any]] = [
            ("context_length", model.get("context_length")),
            ("max_model_len", model.get("max_model_len")),
            ("max_context_length", model.get("max_context_length")),
            ("context_window", model.get("context_window")),
            ("max_position_embeddings", model.get("max_position_embeddings")),
            ("n_ctx", model.get("n_ctx")),
        ]
        top_provider = model.get("top_provider")
        if isinstance(top_provider, dict):
            candidates.append(
                ("top_provider.context_length", top_provider.get("context_length"))
            )
        for source, value in candidates:
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                return int(value), f"openai_models:{source}"
        return None

    @staticmethod
    def _remote_accounting_envelope(
        messages: list[dict[str, str]],
    ) -> tuple[str, list[dict[str, int]]]:
        pieces: list[str] = []
        offsets: list[dict[str, int]] = []
        cursor = 0
        for index, message in enumerate(messages, start=1):
            content = message["content"]
            prefix = (
                f"<swaag-openai-message index={index} role={message['role']} bytes={len(content.encode('utf-8'))}>\n"
            )
            pieces.append(prefix)
            cursor += len(prefix)
            start = cursor
            pieces.append(content)
            cursor += len(content)
            offsets.append({"start": start, "end": cursor})
            suffix = "\n</swaag-openai-message>\n"
            pieces.append(suffix)
            cursor += len(suffix)
        pieces.append("<swaag-openai-generation/>\n")
        return "".join(pieces), offsets

    def _remote_tokenize_url(self) -> str:
        endpoint = self.config.model.tokenize_endpoint.strip()
        if endpoint.startswith(("http://", "https://")):
            return endpoint
        parsed = urlparse(self._base)
        if endpoint.startswith("/"):
            return f"{parsed.scheme}://{parsed.netloc}{endpoint}"
        return f"{self._base}/{endpoint}"

    def _chat_template_options(self) -> dict[str, Any]:
        mode = self.config.model.thinking_mode
        options = dict(self.config.model.chat_template_kwargs)
        if mode == "server_default":
            return {"chat_template_kwargs": options} if options else {}
        if self.config.model.provider_name.lower() not in {"vllm", "vllm-openai", "vllm_openai", "llama.cpp", "llama_cpp"}:
            raise ModelClientError("Explicit thinking_mode requires a verified vLLM or llama.cpp adapter")
        enabled = mode == "enabled"
        if "enable_thinking" in options and options["enable_thinking"] != enabled:
            raise ModelClientError("thinking_mode conflicts with chat_template_kwargs.enable_thinking")
        options["enable_thinking"] = enabled
        return {"chat_template_kwargs": options}

    def _private_llama_chat_root(self) -> str | None:
        """Only trust a verified private llama.cpp HTTP transport for native chat counting.

        Generic OpenAI-compatible providers use their own message-tokenization
        API and must never be probed with llama.cpp-specific endpoints.
        """
        if (self.config.model.provider_name.strip().lower() not in
                {"llama.cpp", "llama_cpp", "llamacpp"} or not self._uses_chat_transport):
            return None
        parsed = urlparse(self._base)
        if (parsed.scheme not in {"http", "https"} or parsed.path not in {"", "/v1"}
                or parsed.username or parsed.password or parsed.query or parsed.fragment):
            return None
        if parsed.hostname not in {"localhost"}:
            try:
                address = ipaddress.ip_address(parsed.hostname or "")
            except ValueError:
                return None
            if not (address.is_private or address.is_loopback):
                return None
        return self._base[:-3] if parsed.path == "/v1" else self._base

    def _booked_chat_messages(
        self, messages: list[dict[str, str]],
    ) -> list[dict[str, str]]:
        """Keep exact content inside trim-resistant boundaries on the booked Q4 route.

        The Qwen GGUF chat template trims message boundaries. Protect only
        affected messages, retain native roles and original content, and use
        the same wire representation for tokenization and generation.
        """
        if self.booked_transport is None:
            return messages
        return [
            {**message, "content": (
                "<swaag-message-content>\n" + message["content"]
                + "\n</swaag-message-content>"
                if message["content"] != message["content"].strip()
                else message["content"]
            )}
            for message in messages
        ]

    def _booked_native_props_identity(self, props: dict[str, Any]) -> tuple[str, int]:
        """Bind the native template and actual per-slot capacity, not training context."""
        cap = self.booked_transport.validate_context_properties(props)
        template = props.get("chat_template")
        if not isinstance(template, str) or not template.strip():
            raise ModelQ4MetadataError(method="GET", path="/props",
                                       reason_code="metadata_chat_template_invalid")
        identity = {
            "model_alias": props.get("model_alias"), "model_path": props.get("model_path"),
            "model_ftype": props.get("model_ftype"), "build_info": props.get("build_info"),
            "chat_template": template, "chat_template_caps": props.get("chat_template_caps"),
            "bos_token": props.get("bos_token"), "eos_token": props.get("eos_token"),
            "context_limit": cap,
        }
        return sha256_text(stable_json_dumps(identity, indent=None)), cap

    def _llama_chat_template_token_count(
        self,
        messages: list[dict[str, str]],
        *,
        llama_root: str,
        booked_before: tuple[str, int] | None = None,
    ) -> tuple[int, int | None, str]:
        """Count the exact llama.cpp native chat serialization, with identity checks.

        The remote /tokenize API on llama.cpp accepts `content`, NOT a list
        of OpenAI messages. Ask /apply-template to render native roles first.
        This is counting only; it never invokes /completion or changes models.
        """
        timeouts = (
            self.config.model.connect_timeout_seconds,
            min(self.config.model.timeout_seconds, 30),
        )
        def invalid(method: str, path: str, reason: str, legacy: str) -> ModelClientError:
            if self.booked_transport is not None:
                return ModelQ4MetadataError(method=method, path=path, reason_code=reason)
            return ModelClientError(legacy)

        def request_json(method: str, path: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
            call = self._get if method == "GET" else self._post
            kwargs: dict[str, Any] = {
                "timeout": timeouts,
                **self._request_headers_kwargs(),
            }
            if data is not None:
                kwargs["json"] = data
            response = call(f"{llama_root}{path}", **kwargs)
            try:
                response.raise_for_status()
                payload = response.json()
                if not isinstance(payload, dict):
                    raise invalid(method, path, "metadata_non_object",
                                  "Native llama.cpp server returned a non-object response")
                return payload
            finally:
                close = getattr(response, "close", None)
                if callable(close):
                    close()

        def props_identity() -> tuple[str, int | None]:
            props = request_json("GET", "/props")
            template = props.get("chat_template")
            if self.booked_transport is not None:
                return self._booked_native_props_identity(props)
            if not isinstance(template, str) or not template.strip():
                raise invalid("GET", "/props", "metadata_chat_template_invalid",
                              "Local llama.cpp properties lack a usable chat template")
            model_alias = props.get("model_alias")
            if (isinstance(model_alias, str) and model_alias.strip()
                    and model_alias != self.config.model.profile_name):
                raise invalid("GET", "/props", "metadata_model_alias_unverified",
                              "Native tokenization model alias differs from configured model")
            generation = props.get("default_generation_settings")
            n_ctx = generation.get("n_ctx") if isinstance(generation, dict) else None
            if not isinstance(n_ctx, int) or isinstance(n_ctx, bool) or n_ctx <= 0:
                n_ctx = None
            identity = sha256_text(stable_json_dumps({
                "template": template,
                "template_caps": props.get("chat_template_caps"),
                "model_alias": model_alias,
                "model_path": props.get("model_path"),
                "context_limit": n_ctx,
            }, indent=None))
            return identity, n_ctx

        if self.booked_transport is not None:
            # The outer protocol snapshot just read the catalogue and /props,
            # in that order. Borrow its fresh native observation only within
            # this synchronous serialization. The final /props read below
            # must still match it; no observation survives across renderings.
            if booked_before is None:
                raise ModelQ4MetadataError(method="GET", path="/props",
                                           reason_code="metadata_booked_accounting_unavailable")
            identity_before, capacity = booked_before
        else:
            identity_before, capacity = props_identity()
        messages = self._booked_chat_messages(messages)
        rendered = request_json("POST", "/apply-template", {
            "messages": messages,
            **self._chat_template_options(),
        }).get("prompt")
        if not isinstance(rendered, str) or not rendered:
            raise invalid("POST", "/apply-template", "metadata_chat_template_invalid",
                          "Local llama.cpp did not render a native chat template")
        cursor = 0
        for message in messages:
            # If a provider normalizes, truncates or rewrites actual message
            # content, do not claim exact original-message accounting.
            content = message["content"]
            offset = rendered.find(content, cursor)
            if offset < cursor:
                raise invalid("POST", "/apply-template", "metadata_message_content_changed",
                              "Native model template did not preserve original message content")
            cursor = offset + len(content)
        token_payload = request_json("POST", "/tokenize", {
            "content": rendered,
            "add_special": False,
        })
        count = (_booked_tokenizer_response_count(token_payload, has_content=True)
                 if self.booked_transport is not None else _tokenizer_response_count(
                     token_payload, count_field="n_tokens", token_fields=("tokens",),
                     has_content=True))
        if self.booked_transport is not None:
            # apply-template/tokenize are still real native observations. A
            # metadata change is caught by the mandatory fresh dispatch check,
            # so avoid another /props control RPC in this compilation turn.
            return count, capacity, identity_before
        identity_after, capacity_after = props_identity()
        if identity_after != identity_before or capacity_after != capacity:
            raise invalid("GET", "/props", "metadata_chat_identity_changed",
                          "Native llama.cpp chat template changed during token counting")
        return count, capacity_after, identity_after

    def _remote_tokenize_messages(
        self,
        messages: list[dict[str, str]],
    ) -> tuple[int, int | None]:
        response = self._post(
            self._remote_tokenize_url(),
            json={
                "model": self.config.model.profile_name,
                "messages": messages,
                "add_generation_prompt": True,
                **self._chat_template_options(),
            },
            timeout=(
                self.config.model.connect_timeout_seconds,
                min(self.config.model.timeout_seconds, 30),
            ),
            **self._request_headers_kwargs(),
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise ModelClientError(f"Unexpected remote tokenize response: {payload!r}")
        count = _tokenizer_response_count(
            payload, count_field="count", token_fields=("tokens",),
            has_content=bool(messages),
        )
        capacity = payload.get("max_model_len")
        if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity <= 0:
            capacity = None
        return int(count), capacity

    def health(self) -> dict[str, Any]:
        if self._uses_chat_transport:
            model = self._remote_model()
            return {
                "status": "ok",
                "transport": "openai_chat_completions",
                "model": str(model.get("id", "")),
            }
        response = self._get(
            f"{self._base}{self.config.model.health_endpoint}",
            timeout=(self.config.model.connect_timeout_seconds, self.config.model.timeout_seconds),
            **self._request_headers_kwargs(),
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise ModelClientError(f"Unexpected health response: {payload!r}")
        return payload

    def _local_server_process_identity(self) -> dict[str, Any] | None:
        parsed = urlparse(self.config.model.base_url)
        if parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            return None
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        proc_root = Path("/proc")
        try:
            candidates = []
            for child in proc_root.iterdir():
                if not child.name.isdigit():
                    continue
                cmdline_path = child / "cmdline"
                try:
                    raw = cmdline_path.read_bytes()
                except OSError:
                    continue
                if not raw:
                    continue
                args = [part.decode("utf-8", errors="replace") for part in raw.split(b"\0") if part]
                if not args or "llama-server" not in Path(args[0]).name:
                    continue
                matches_port = any(
                    arg == str(port) and index > 0 and args[index - 1] in {"--port", "-p"}
                    for index, arg in enumerate(args)
                )
                if not matches_port:
                    continue
                exe = Path(args[0])
                executable: dict[str, Any] = {"path": str(exe)}
                try:
                    stat = exe.stat()
                    executable.update({"size": stat.st_size, "mtime_ns": stat.st_mtime_ns})
                except OSError as exc:
                    executable["stat_error"] = exc.__class__.__name__
                candidates.append({"argv": args, "executable": executable})
            if not candidates:
                return None
            return sorted(candidates, key=lambda item: stable_json_dumps(item, indent=None))[0]
        except OSError:
            return None

    def cache_identity(self) -> dict[str, Any]:
        """Return a stable identity for every model/server fact that can affect output."""
        configured_identity = self.config.model.model_identity.strip()
        identity: dict[str, Any] = {
            "configured_model_identity": configured_identity,
            "base_url": self.config.model.base_url.rstrip("/"),
            "completion_endpoint": self.config.model.completion_endpoint,
            "profile_name": self.config.model.profile_name,
            "thinking_mode": self.config.model.thinking_mode,
        }
        if self.config.model.chat_template_kwargs:
            identity["chat_template_kwargs"] = dict(self.config.model.chat_template_kwargs)
        if self._uses_chat_transport:
            try:
                model = self._remote_model()
                stable_model = stable_openai_model_metadata(model)
                identity["server_properties_sha256"] = sha256_text(
                    stable_json_dumps(stable_model, indent=None)
                )
                identity["model_alias"] = model.get("id")
                identity["remote_model_metadata"] = stable_model
                identity["transport"] = "openai_chat_completions"
                identity["status"] = "resolved"
            except Exception as exc:
                identity["status"] = "configured_only" if configured_identity else "unresolved"
                identity["probe_error_type"] = exc.__class__.__name__
            return identity
        try:
            response = self._get(
                f"{self._base}/props",
                timeout=(self.config.model.connect_timeout_seconds, min(self.config.model.timeout_seconds, 15)),
                **self._request_headers_kwargs(),
            )
            response.raise_for_status()
            props = response.json()
            if not isinstance(props, dict):
                raise ModelClientError(f"Unexpected model props response: {props!r}")
            model_path = str(props.get("model_path", "")).strip()
            model_file: dict[str, Any] = {"path": model_path}
            if model_path:
                try:
                    stat = Path(model_path).stat()
                    model_file.update({"size": stat.st_size, "mtime_ns": stat.st_mtime_ns})
                except OSError as exc:
                    model_file["stat_error"] = exc.__class__.__name__
            stable_props = stable_llama_server_properties(props)
            stable_props["model_file"] = model_file
            identity["server_properties_sha256"] = sha256_text(
                stable_json_dumps(stable_props, indent=None)
            )
            identity["model_alias"] = props.get("model_alias")
            identity["model_file"] = model_file
            identity["server_build_info"] = props.get("build_info")
            local_process_identity = self._local_server_process_identity()
            if local_process_identity is not None:
                identity["local_server_process_sha256"] = sha256_text(
                    stable_json_dumps(local_process_identity, indent=None)
                )
                identity["local_server_process"] = local_process_identity
            identity["status"] = "resolved"
        except Exception as exc:
            identity["status"] = "configured_only" if configured_identity else "unresolved"
            identity["probe_error_type"] = exc.__class__.__name__
        return identity

    def server_context_limit(self) -> int:
        if self._uses_chat_transport:
            return self.context_limit_resolution()[0]
        response = self._get(
            f"{self._base}/props",
            timeout=(
                self.config.model.connect_timeout_seconds,
                min(self.config.model.timeout_seconds, 15),
            ),
            **self._request_headers_kwargs(),
        )
        response.raise_for_status()
        props = response.json()
        if not isinstance(props, dict):
            raise ModelClientError(f"Unexpected model props response: {props!r}")
        generation = props.get("default_generation_settings")
        if not isinstance(generation, dict):
            raise ModelClientError("Model props are missing default_generation_settings")
        n_ctx = generation.get("n_ctx")
        if not isinstance(n_ctx, int) or isinstance(n_ctx, bool) or n_ctx <= 0:
            raise ModelClientError(f"Model props contain invalid n_ctx: {n_ctx!r}")
        return int(n_ctx)

    def _prompt_template_identity(self) -> dict[str, str]:
        return ({"chat_template_kwargs_sha256": sha256_text(
            stable_json_dumps(self.config.model.chat_template_kwargs, indent=None))}
            if self.config.model.chat_template_kwargs else {})

    def _chat_protocol_identity(
        self, model: dict[str, Any], *, booked_native: tuple[str, int] | None = None,
    ) -> dict[str, str]:
        """Construct the protocol identity from observations made by the caller."""
        template_identity = self._prompt_template_identity()
        if self.booked_transport is not None:
            if booked_native is None:
                raise ModelQ4MetadataError(method="GET", path="/props",
                                           reason_code="metadata_booked_accounting_unavailable")
            native_identity, capacity = booked_native
            template_identity.update(
                booked_message_encoding="lossless_boundary_envelope_v1",
                booked_native_props_sha256=native_identity,
                booked_context_limit=str(capacity),
            )
        elif booked_native is not None:
            raise ModelClientError("Unexpected booked metadata on ordinary chat transport")
        return {
            **template_identity,
            "serialization": "provider_opaque_openai_chat_v1",
            "thinking_mode": self.config.model.thinking_mode,
            "model_metadata_sha256": sha256_text(
                stable_json_dumps(stable_openai_model_metadata(model), indent=None)
            ),
            "model_alias": str(model.get("id", "")),
            "configured_model_identity": self.config.model.model_identity.strip(),
            "completion_endpoint": completion_url(
                self.config.model.base_url,
                self.config.model.completion_endpoint,
            ),
        }

    def _prompt_protocol_identity(self) -> dict[str, str]:
        if self._uses_chat_transport:
            if self.booked_transport is not None:
                shared = getattr(self.booked_transport, "_verified_protocol_identity", None)
                if isinstance(shared, dict) and shared:
                    return dict(shared)
            model = self._remote_model()
            native = None
            if self.booked_transport is not None:
                root = self._private_llama_chat_root()
                if root is None:
                    raise ModelQ4MetadataError(method="GET", path="/props",
                                               reason_code="metadata_native_route_unverified")
                response = self._get(root + "/props", timeout=(
                    self.config.model.connect_timeout_seconds,
                    min(self.config.model.timeout_seconds, 15)),
                    **self._request_headers_kwargs())
                try:
                    response.raise_for_status()
                    native = self._booked_native_props_identity(response.json())
                finally:
                    response.close()
            return self._chat_protocol_identity(model, booked_native=native)
        template_identity = self._prompt_template_identity()
        response = self._get(
            f"{self._base}/props",
            timeout=(
                self.config.model.connect_timeout_seconds,
                min(self.config.model.timeout_seconds, 15),
            ),
            **self._request_headers_kwargs(),
        )
        response.raise_for_status()
        props = response.json()
        if not isinstance(props, dict):
            raise ModelClientError(f"Unexpected model props response: {props!r}")
        template = props.get("chat_template")
        if not isinstance(template, str) or not template.strip():
            raise ModelClientError("Model props are missing a usable chat_template")
        model_path = str(props.get("model_path", ""))
        model_file: dict[str, Any] = {"path": model_path}
        if model_path:
            try:
                stat = Path(model_path).stat()
                model_file.update({"size": stat.st_size, "mtime_ns": stat.st_mtime_ns})
            except OSError as exc:
                model_file["stat_error"] = exc.__class__.__name__
        generation = props.get("default_generation_settings")
        n_ctx = generation.get("n_ctx") if isinstance(generation, dict) else None
        return {
            **template_identity,
            "serialization": "llama_cpp_exact_message_boundaries_v1",
            "thinking_mode": self.config.model.thinking_mode,
            "chat_template_sha256": sha256_text(template),
            "chat_template_caps_sha256": sha256_text(
                stable_json_dumps(props.get("chat_template_caps"), indent=None)
            ),
            "bos_token_sha256": sha256_text(str(props.get("bos_token", ""))),
            "eos_token_sha256": sha256_text(str(props.get("eos_token", ""))),
            "context_limit": str(n_ctx if isinstance(n_ctx, int) else ""),
            "model_file_sha256": sha256_text(
                stable_json_dumps(model_file, indent=None)
            ),
            "model_alias": str(props.get("model_alias", "")),
            "server_build_info": str(props.get("build_info", "")),
        }

    @staticmethod
    def _preserve_native_message_boundaries(
        prompt: str, messages: list[dict[str, str]],
    ) -> str:
        """Restore only template-trimmed boundary whitespace in the raw prompt.

        Native /completion consumes this exact string, so accounting and generation
        both retain the original content, including indentation and final newlines.
        Other template transformations remain unsupported rather than hidden.
        """
        pieces: list[str] = []
        cursor = 0
        for message in messages:
            content = message["content"]
            matched = content
            offset = prompt.find(content, cursor)
            if offset < 0:
                matched = content.strip()
                offset = prompt.find(matched, cursor) if matched else -1
            if offset < cursor:
                raise ModelClientError(
                    "Model chat template transformed message content beyond boundary whitespace"
                )
            pieces.extend((prompt[cursor:offset], content))
            cursor = offset + len(matched)
        pieces.append(prompt[cursor:])
        return "".join(pieces)

    def render_chat_prompt(self, messages: list[dict[str, str]]) -> dict[str, str]:
        if not messages or any(
            not isinstance(item, dict)
            or item.get("role") not in {"system", "user", "assistant"}
            or not isinstance(item.get("content"), str)
            for item in messages
        ):
            raise ModelClientError("Chat-template messages are invalid")
        if self._uses_chat_transport:
            if self.booked_transport is not None:
                # Serialize observations on this client. A failed re-render
                # cannot leave the old exact observation available for reuse.
                with self._booked_prompt_lock:
                    return self._render_opaque_chat_prompt(messages)
            return self._render_opaque_chat_prompt(messages)
        return self._render_native_text_prompt(messages)

    def _render_opaque_chat_prompt(self, messages: list[dict[str, str]]) -> dict[str, str]:
        prompt, message_offsets = self._remote_accounting_envelope(messages)
        prompt_key = sha256_text(prompt)
        if self.booked_transport is not None:
            self._remote_prompt_tokens.pop(prompt_key, None)
            self._booked_prompt_observations.pop(prompt_key, None)
        if self.booked_transport is not None and self._booked_protocol_snapshot is not None:
            before = dict(self._booked_protocol_snapshot)
        else:
            before = self._prompt_protocol_identity()
        token_count = ""
        tokenizer_context_limit = ""
        token_strategy = "conservative_estimator_required"
        booked_after = None
        try:
            llama_root = self._private_llama_chat_root()
            if llama_root is None:
                if self.booked_transport is not None:
                    raise ModelQ4MetadataError(method="GET", path="/props",
                                               reason_code="metadata_native_route_unverified")
                exact_count, discovered_limit = self._remote_tokenize_messages(messages)
                counted_via = "provider_tokenize_messages"
            else:
                booked_before = None
                if self.booked_transport is not None:
                    booked_before = (
                        before["booked_native_props_sha256"],
                        int(before["booked_context_limit"]),
                    )
                exact_count, discovered_limit, native_after = self._llama_chat_template_token_count(
                    messages, llama_root=llama_root, booked_before=booked_before,
                )
                if self.booked_transport is not None:
                    booked_after = (native_after, discovered_limit)
                counted_via = "llama_cpp_native_chat_template_tokenize"
        except Exception:
            if self.booked_transport is not None:
                raise
            # Never pretend that an unavailable/altered tokenizer is exact.
            # Keep the existing conservative capacity admission fallback.
            pass
        else:
            token_count = str(exact_count)
            tokenizer_context_limit = str(discovered_limit or "")
            token_strategy = counted_via
        if self.booked_transport is not None:
            # Do not repeat fragile broker-protected metadata RPCs between
            # turns. verify_booked_dispatch() performs the fresh control check
            # immediately before any model request.
            after = before
        else:
            after = self._prompt_protocol_identity()
        if before != after:
            if self.booked_transport is not None:
                raise ModelQ4MetadataError(method="GET", path="/v1/models",
                                           reason_code="metadata_model_identity_changed")
            raise ModelClientError(
                "Model metadata changed while serializing the request"
            )
        protocol_sha = sha256_text(stable_json_dumps(before, indent=None))
        # Never publish exact accounting from a rejected observation.
        if token_count:
            if self.booked_transport is not None:
                if tokenizer_context_limit != before.get("booked_context_limit"):
                    raise ModelQ4MetadataError(method="GET", path="/props",
                                               reason_code="metadata_context_budget_changed")
                observation = _BookedPromptObservation(
                    protocol_sha256=protocol_sha,
                    context_limit=int(tokenizer_context_limit),
                    input_tokens=exact_count,
                    wire_messages_sha256=sha256_text(stable_json_dumps(
                        self._booked_chat_messages(messages), indent=None)),
                    template_options_sha256=sha256_text(stable_json_dumps(
                        self._chat_template_options(), indent=None)),
                )
                self._booked_prompt_observations[prompt_key] = observation
            self._remote_prompt_tokens[prompt_key] = exact_count
            if self.booked_transport is not None:
                bound = max(1, int(self.config.context.max_token_count_cache_entries))
                while len(self._booked_prompt_observations) > bound:
                    evicted = next(iter(self._booked_prompt_observations))
                    self._booked_prompt_observations.pop(evicted)
                    self._remote_prompt_tokens.pop(evicted, None)
        return {
            "prompt": prompt,
            "prompt_protocol_sha256": protocol_sha,
            "prompt_serialization_exact": "false",
            "prompt_serialization_strategy": "provider_opaque_openai_chat_v1",
            "message_content_offsets": stable_json_dumps(
                message_offsets,
                indent=None,
            ),
            "input_token_count": token_count,
            "input_token_strategy": token_strategy,
            "tokenizer_context_limit": tokenizer_context_limit,
            **before,
        }
    def _render_native_text_prompt(self, messages: list[dict[str, str]]) -> dict[str, str]:
        before = self._prompt_protocol_identity()
        response = self._post(
            f"{self._base}/apply-template",
            json={"messages": messages, **self._chat_template_options()},
            timeout=(
                self.config.model.connect_timeout_seconds,
                min(self.config.model.timeout_seconds, 30),
            ),
            **self._request_headers_kwargs(),
        )
        response.raise_for_status()
        payload = response.json()
        prompt = payload.get("prompt") if isinstance(payload, dict) else None
        if not isinstance(prompt, str) or not prompt:
            raise ModelClientError(f"Unexpected apply-template response: {payload!r}")
        prompt = self._preserve_native_message_boundaries(prompt, messages)
        after = self._prompt_protocol_identity()
        if before != after:
            raise ModelClientError(
                "Model or chat template changed while serializing the request"
            )
        return {
            "prompt": prompt,
            "prompt_protocol_sha256": sha256_text(
                stable_json_dumps(before, indent=None)
            ),
            **before,
        }

    def _require_booked_prompt_observation(
        self, prompt: str, protocol_sha256: str, report: BudgetReport,
    ) -> _BookedPromptObservation:
        def fail(reason):
            return ModelQ4MetadataError(method="GET", path="/props", reason_code=reason)
        if self.booked_transport is None:
            raise fail("metadata_booked_accounting_unavailable")
        observed = self._booked_prompt_observations.get(sha256_text(prompt))
        if observed is None or observed.protocol_sha256 != protocol_sha256:
            raise fail("metadata_prompt_observation_unverified")
        if type(report.context_limit) is not int or report.context_limit != observed.context_limit:
            raise fail("metadata_context_budget_changed")
        if (report.exact is not True or type(report.input_tokens) is not int
                or report.input_tokens != observed.input_tokens):
            raise fail("metadata_token_budget_changed")
        numbers = (report.input_tokens, report.reserved_response_tokens,
                   report.safety_margin_tokens, report.required_tokens)
        if (any(type(n) is not int or n < 0 for n in numbers)
                or sum(numbers[:3]) != report.required_tokens
                or report.fits is not (report.required_tokens <= report.context_limit)):
            raise fail("metadata_budget_arithmetic_invalid")
        return observed

    def verify_booked_prompt_accounting(
        self, prompt: str, protocol_sha256: str, report: BudgetReport,
    ) -> None:
        """Local check of the exact count and slot capacity used by compilation.

        Overflow is allowed here so the normal semantic reduction can operate.
        No metadata request is sent by this method.
        """
        with self._booked_prompt_lock:
            self._require_booked_prompt_observation(prompt, protocol_sha256, report)

    def verify_booked_dispatch(
        self, prompt: str, protocol_sha256: str, report: BudgetReport,
        request: dict[str, Any],
    ) -> None:
        """Revalidate the compiled budget and actual wire messages before POST."""
        with self._booked_prompt_lock:
            observed = self._require_booked_prompt_observation(prompt, protocol_sha256, report)
            if (report.fits is not True or report.reserved_response_tokens <= 0
                    or type(request.get("max_tokens")) is not int
                    or request["max_tokens"] != report.reserved_response_tokens
                    or request.get("model") != self.config.model.model_identity):
                raise ModelQ4MetadataError(method="GET", path="/props",
                                           reason_code="metadata_dispatch_budget_unverified")
            messages = request.get("messages")
            if (not isinstance(messages, list) or not messages
                    or sha256_text(stable_json_dumps(messages, indent=None))
                        != observed.wire_messages_sha256):
                raise ModelQ4MetadataError(method="GET", path="/props",
                                           reason_code="metadata_dispatch_messages_changed")
            options = {"chat_template_kwargs": request["chat_template_kwargs"]} if (
                "chat_template_kwargs" in request) else {}
            if sha256_text(stable_json_dumps(options, indent=None)) != observed.template_options_sha256:
                raise ModelQ4MetadataError(method="GET", path="/props",
                                           reason_code="metadata_dispatch_template_options_changed")
            # The active booking already has a verified protocol snapshot. Reuse it
            # for later dispatches in the same booking rather than repeating fragile
            # read-only broker metadata RPCs after every tool step. The snapshot is
            # cleared when the booking scope exits or a metadata check actually fails.
            if self._booked_protocol_snapshot is not None:
                current = dict(self._booked_protocol_snapshot)
            else:
                current = self._prompt_protocol_identity()
            if (sha256_text(stable_json_dumps(current, indent=None)) != protocol_sha256
                    or current.get("booked_context_limit") != str(report.context_limit)):
                raise ModelQ4MetadataError(method="GET", path="/props",
                                           reason_code="metadata_prompt_protocol_changed")
            # Only a fresh dispatch-time snapshot is eligible for reuse on the
            # next turn. This keeps compilation cheap without weakening the
            # last control check before model-side effects.
            self._booked_protocol_snapshot = dict(current)
            if self.booked_transport is not None:
                self.booked_transport._verified_protocol_identity = dict(current)

    def verify_prompt_protocol(self, prompt_protocol_sha256: str) -> None:
        current = sha256_text(
            stable_json_dumps(self._prompt_protocol_identity(), indent=None)
        )
        if current != prompt_protocol_sha256:
            if self.booked_transport is not None:
                raise ModelQ4MetadataError(method="GET", path="/v1/models",
                                           reason_code="metadata_model_identity_changed")
            raise ModelClientError(
                "Model or chat template changed after context compilation"
            )

    def server_slot_resolution(self) -> tuple[int, str]:
        if self._uses_chat_transport:
            # The standard chat API does not advertise admission capacity.
            return 1, "conservative_fallback:openai_transport"
        return self.server_slot_count(), "server_props:total_slots"

    def server_slot_count(self) -> int:
        if self._uses_chat_transport:
            return 1
        response = self._get(
            f"{self._base}/props",
            timeout=(
                self.config.model.connect_timeout_seconds,
                min(self.config.model.timeout_seconds, 15),
            ),
            **self._request_headers_kwargs(),
        )
        response.raise_for_status()
        props = response.json()
        if not isinstance(props, dict):
            raise ModelClientError(f"Unexpected model props response: {props!r}")
        total_slots = props.get("total_slots")
        if (
            not isinstance(total_slots, int)
            or isinstance(total_slots, bool)
            or total_slots <= 0
        ):
            raise ModelClientError(
                f"Model props contain invalid total_slots: {total_slots!r}"
            )
        return int(total_slots)

    def context_limit_resolution(self) -> tuple[int, str]:
        if self.booked_transport is not None:
            # Read actual per-slot capacity, not the model's training context.
            return self.booked_transport.context_limit(self.config), "booked_server_props:n_ctx"
        if self._uses_chat_transport:
            model = self._remote_model()
            discovered = self._remote_context_from_model(model)
            if discovered is not None:
                return discovered
            try:
                _count, tokenizer_limit = self._remote_tokenize_messages(
                    [
                        {"role": "system", "content": "Capacity probe."},
                        {"role": "user", "content": "Count this request."},
                    ]
                )
            except Exception:
                tokenizer_limit = None
            if tokenizer_limit is not None:
                return tokenizer_limit, "provider_tokenize:max_model_len"
            fallback = self.config.model.remote_context_limit_fallback
            if fallback > 0:
                return fallback, "configured:model.remote_context_limit_fallback"
            raise ModelClientError(
                "Remote OpenAI-compatible backend exposed no context capacity; "
                "set model.remote_context_limit_fallback explicitly only when the deployed limit is known"
            )
        return self.server_context_limit(), "server_props:n_ctx"

    @contextmanager
    def tokenization_scope(self) -> Iterator[None]:
        """Reuse native tokenizer connections for one synchronous compilation.

        Sessions belong to a client and OS thread, never to shared async context.
        Nested scopes borrow the outer owner; errors/cancellation close its pool.
        Generation, cancellation transport and backend probes are unaffected.
        """
        if self.booked_transport is not None or self._uses_chat_transport or getattr(self._tokenization_transport, "session", None) is not None:
            yield
            return
        with requests.Session() as session:
            self._tokenization_transport.session = session
            try:
                yield
            finally:
                del self._tokenization_transport.session

    def _booked_scalar_tokens(self, text: str) -> int:
        # The enrolled llama.cpp resident exposes the exact native tokenizer
        # on the same authorized service, including for non-chat fragments.
        root = self._private_llama_chat_root()
        if self.booked_transport is None or root is None:
            raise ModelClientError("Booked native scalar tokenizer unavailable")
        response = self._post(root + "/tokenize",
                              json={"content": text, "add_special": False},
                              timeout=(self.config.model.connect_timeout_seconds,
                                       self.config.model.timeout_seconds))
        try:
            response.raise_for_status()
            return _booked_tokenizer_response_count(
                response.json(), has_content=bool(text))
        finally:
            response.close()

    def tokenize(self, text: str) -> int:
        if self._uses_chat_transport:
            recorded = self._remote_prompt_tokens.get(sha256_text(text))
            if recorded is not None:
                return recorded
            if self.booked_transport is not None:
                return self._booked_scalar_tokens(text)
            raise ModelClientError(
                "Exact tokenization is unavailable for this opaque OpenAI-compatible prompt fragment"
            )
        session = getattr(self._tokenization_transport, "session", None)
        if session is not None:
            # Match the previous per-request Session behavior: server cookies
            # must not silently become cross-request authentication/state.
            session.cookies.clear()
        post = self._post if session is None else session.post
        response = post(
            f"{self._base}{self.config.model.tokenize_endpoint}",
            json={"content": text},
            timeout=(self.config.model.connect_timeout_seconds, self.config.model.timeout_seconds),
            **self._request_headers_kwargs(),
        )
        try:
            response.raise_for_status()
            payload = response.json()
            return _tokenizer_response_count(
                payload, count_field="n_tokens", token_fields=("tokens", "token_ids"),
                has_content=bool(text.strip()),
            )
        finally:
            response.close()

    def count_text(self, text: str) -> CountResult:
        if self._uses_chat_transport:
            recorded = self._remote_prompt_tokens.get(sha256_text(text))
            if recorded is not None:
                return CountResult(
                    tokens=recorded,
                    exact=True,
                    strategy="provider_tokenize_messages",
                )
            if self.booked_transport is not None:
                return CountResult(tokens=self._booked_scalar_tokens(text),
                                   exact=True, strategy="booked_llama_cpp_scalar")
            return ConservativeEstimator().count_text(text)
        return CountResult(
            tokens=self.tokenize(text),
            exact=True,
            strategy="llama_cpp_server",
        )

    def tokenize_output(self, text: str) -> int:
        """Count plain generated text without a chat template or special tokens.

        Chat-fragment accounting remains separate from this verified vLLM
        completion-tokenizer adapter. Other providers retain their fallback.
        """
        if not self._uses_chat_transport:
            return self.tokenize(text)
        if self.booked_transport is not None:
            return self._booked_scalar_tokens(text)
        if self.config.model.provider_name.lower() not in {"vllm", "vllm-openai", "vllm_openai"}:
            raise ModelClientError("Exact output tokenization is unavailable for this provider")
        response = self._post(
            self._remote_tokenize_url(),
            json={"model": self.config.model.profile_name, "prompt": text,
                  "add_special_tokens": False},
            timeout=(self.config.model.connect_timeout_seconds,
                     min(self.config.model.timeout_seconds, 30)),
            **self._request_headers_kwargs(),
        )
        try:
            response.raise_for_status()
            payload = response.json()
            return _tokenizer_response_count(
                payload, count_field="count", token_fields=("tokens",),
                has_content=bool(text.strip()),
            )
        finally:
            response.close()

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
        mode = contract.mode
        structured_output_mode = self.config.model.structured_output_mode
        if structured_output_mode != "server_schema":
            raise ModelClientError("Every live model call must use server_schema structured output mode")
        if live_mode and (len(prompt) > 1200 or max_tokens > 192):
            timeout_seconds = self.config.model.benchmark_timeout_seconds
        elif kind == "verification":
            timeout_seconds = self.config.model.verification_timeout_seconds
        elif mode == "json_schema":
            timeout_seconds = self.config.model.structured_timeout_seconds
        else:
            raise ModelClientError(f"Unsupported unconstrained contract mode for live model call: {mode}")
        timeout_seconds = max(timeout_seconds, self.config.model.timeout_seconds)
        return CompletionRequestPolicy(
            profile_name=self.config.model.profile_name,
            structured_output_mode=structured_output_mode,
            effective_contract_mode=mode,
            effective_timeout_seconds=timeout_seconds,
            progress_poll_seconds=self.config.model.progress_poll_seconds,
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
        policy = self.select_request_policy(
            contract=contract,
            kind=kind,
            prompt=prompt,
            max_tokens=max_tokens,
            live_mode=live_mode,
        )
        return contract, policy

    def _require_portable_schema(self, contract: ContractSpec) -> dict[str, Any]:
        if contract.mode != "json_schema":
            raise ModelClientError(f"Every live model call must use json_schema, got {contract.mode!r} for {contract.name}")
        if not contract.json_schema:
            raise ModelClientError(f"JSON schema contract {contract.name} is missing schema")
        try:
            assert_portable_json_schema(contract.json_schema, schema_name=contract.name)
        except PortableSchemaError as exc:
            raise ModelClientError(f"Contract {contract.name} is not portable: {exc}") from exc
        return contract.json_schema

    def build_completion_request(
        self,
        prompt: str,
        *,
        max_tokens: int,
        contract: ContractSpec,
        temperature: float | None = None,
        messages: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        schema = self._require_portable_schema(contract)
        effective_temperature = self.config.model.temperature if temperature is None else temperature
        if uses_chat_completions_transport(self.config.model.base_url, self.config.model.completion_endpoint):
            request = {
                "model": self.config.model.profile_name,
                "messages": self._booked_chat_messages(
                    messages or [{"role": "user", "content": prompt}]
                ),
                "max_tokens": max_tokens,
                "temperature": effective_temperature,
                "top_p": self.config.model.top_p,
                "seed": self.config.model.seed,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": contract.name.replace(":", "_"),
                        "strict": True,
                        "schema": schema,
                    },
                },
            }
            request.update(self._chat_template_options())
            if self._is_openrouter:
                request["provider"] = {"require_parameters": True}
            if self.config.model.stop:
                request["stop"] = list(self.config.model.stop)
            return request
        request = {
            "prompt": prompt,
            "n_predict": max_tokens,
            "temperature": effective_temperature,
            "top_p": self.config.model.top_p,
            "seed": self.config.model.seed,
            "json_schema": schema,
        }
        if self.config.model.stop:
            request["stop"] = list(self.config.model.stop)
        return request

    def _token_timeout_seconds(self, timeout_seconds: int | None = None) -> float:
        raw = os.environ.get("SWAAG_MODEL_TOKEN_TIMEOUT_SECONDS")
        if raw is None or raw.strip() == "":
            return max(1.0, float(timeout_seconds if timeout_seconds is not None else self.config.model.timeout_seconds))
        try:
            value = float(raw)
        except ValueError:
            value = float(timeout_seconds if timeout_seconds is not None else self.config.model.timeout_seconds)
        return max(1.0, value)

    def send_completion(
        self, payload: dict[str, Any], *, timeout_seconds: int | None = None,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        cancel_check: Callable[[], bool] | None = None, cancel_poll_seconds: float = 0.05,
        private_loopback_only: bool = False,
        require_sse_done: bool = False,
        private_broker_admitted_only: bool = False,
    ) -> CompletionResult:
        if private_loopback_only and private_broker_admitted_only:
            raise ModelClientError("Only one strict native transport mode may be selected")
        if require_sse_done and not (private_loopback_only or private_broker_admitted_only):
            raise ModelClientError(
                "Strict native SSE terminal proof valid only on scoped private loopback or broker-admitted private adapter"
            )
        if self.booked_transport is not None:
            if private_loopback_only:
                raise ModelClientError("Core Q4 booking cannot use a different local route")
            return self._send_completion(
                payload, timeout_seconds=timeout_seconds,
                progress_callback=progress_callback, cancel_check=cancel_check,
                cancel_poll_seconds=cancel_poll_seconds,
                private_broker_admitted_only=True,
                require_sse_done=self._uses_chat_transport,
            )
        if private_loopback_only or private_broker_admitted_only:
            # The experimental native tool adapter may be exercised only on
            # an explicit numeric loopback address. Skip all backend telemetry
            # probes and bypass proxy/environment routing for this ONE local
            # model POST; never follow a loopback server redirect elsewhere.
            return self._send_completion(
                payload, timeout_seconds=timeout_seconds,
                progress_callback=progress_callback,cancel_check=cancel_check,
                cancel_poll_seconds=cancel_poll_seconds,
                private_loopback_only=private_loopback_only,
                private_broker_admitted_only=private_broker_admitted_only,
                require_sse_done=require_sse_done,
            )
        with self.activity_monitor().observing() as monitor:
            monitor.wait_for_sample(2.1)
            observation = monitor.snapshot()
            verified_backend = bool(observation.get("supported") and not observation.get("stale"))
            if float(self.config.model.llama_cpp_idle_slot_wait_seconds) > 0:
                # Keep observing even if the FIRST sample was unavailable.
                # A later verified idle sample within the bounded wait may
                # safely authorize the one original HTTP dispatch; otherwise
                # fail closed with no model request sent.
                self._await_llama_cpp_slot_before_dispatch(
                    monitor,
                    cancel_check=cancel_check,
                    progress_callback=progress_callback,
                )
                verified_backend = True
            return self._send_completion(payload, timeout_seconds=timeout_seconds,
                progress_callback=progress_callback, cancel_check=cancel_check,
                cancel_poll_seconds=cancel_poll_seconds,
                backend_monitor=monitor if verified_backend else None)

    def _await_llama_cpp_slot_before_dispatch(
        self,
        monitor: BackendActivityMonitor | None,
        *,
        cancel_check: Callable[[], bool] | None,
        progress_callback: Callable[[dict[str, Any]], None] | None,
    ) -> None:
        """Bounded read-only shared-slot admission before ANY model HTTP POST.

        The llama.cpp /slots observation is backend-level evidence, not a
        provider reservation or a correlation of the subsequent request ID.
        An idle snapshot can race another caller; never promise exclusivity.
        """
        wait_limit = float(self.config.model.llama_cpp_idle_slot_wait_seconds)
        if wait_limit <= 0:
            return
        if self.config.model.provider_name.strip().lower() not in {
            "llama.cpp", "llama_cpp", "llamacpp",
        }:
            raise ModelBackendSlotAdmissionError(
                "Native idle-slot admission requires a verified llama.cpp provider; "
                "model request was not sent"
            )
        started = time.monotonic()
        deadline = started + wait_limit
        last_state = "no_verified_slot_sample"
        while True:
            try:
                cancelled = bool(cancel_check()) if cancel_check is not None else False
            except Exception as exc:
                # Unknown cancellation state is NOT authorization to enqueue.
                # Fail closed before sending the model HTTP request.
                raise ModelBackendSlotAdmissionError(
                    "Cancellation authority could not be verified during slot admission; "
                    "the model HTTP request was NOT sent"
                ) from exc
            if cancelled:
                raise ModelCallPreempted(
                    "Model admission cancelled before any provider model request was sent"
                )
            snapshot = monitor.snapshot() if monitor is not None else {}
            slots = snapshot.get("slots")
            verified = (
                snapshot.get("supported") is True
                and snapshot.get("stale") is False
                and snapshot.get("source") == "llama.cpp:/slots"
                and isinstance(slots, list)
                and bool(slots)
                and all(isinstance(item, dict)
                        and isinstance(item.get("is_processing"), bool)
                        for item in slots)
            )
            if verified and any(not item["is_processing"] for item in slots):
                if progress_callback is not None:
                    progress_callback({
                        "backend_activity": {
                            **snapshot,
                            "admission_phase": "pre_dispatch_idle_observed",
                            "request_attribution": "backend_only",
                            "model_http_request_sent": False,
                            "waited_seconds": round(time.monotonic() - started, 3),
                        },
                        "elapsed_seconds": 0.0,
                        "timeout_policy": "bounded_read_only_llama_cpp_slot_admission",
                    })
                return
            last_state = (
                "all_llama_cpp_slots_processing"
                if verified else "llama_cpp_slot_observation_unverified"
            )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ModelBackendSlotAdmissionError(
                    f"Native llama.cpp model slot admission expired after "
                    f"{wait_limit:.2f} seconds ({last_state}); "
                    "the model HTTP request was NOT sent"
                )
            time.sleep(min(0.05, remaining))

    def _send_completion(
        self,
        payload: dict[str, Any],
        *,
        timeout_seconds: int | None = None,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
        cancel_poll_seconds: float = 0.05,
        backend_monitor: BackendActivityMonitor | None = None,
        private_loopback_only: bool = False,
        require_sse_done: bool = False,
        private_broker_admitted_only: bool = False,
    ) -> CompletionResult:
        if private_loopback_only and private_broker_admitted_only:
            raise ModelClientError("Only one strict native transport mode may be selected")
        if require_sse_done and not (private_loopback_only or private_broker_admitted_only):
            raise ModelClientError("SSE completion-marker requirement allowed only on scoped private loopback or broker-admitted private adapter")
        progress_lock = threading.RLock()
        def publish_progress(payload):
            if progress_callback is not None:
                with progress_lock:
                    progress_callback(payload)
        token_timeout_seconds = self._token_timeout_seconds(timeout_seconds)
        fail_safe_timeout_seconds = max(
            1.0, float(self.config.model.fail_safe_timeout_seconds)
        )
        hard_generation_seconds = float(self.config.model.max_generation_wall_seconds)
        if not 1.0 <= hard_generation_seconds <= 86400.0:
            raise ValueError("model.max_generation_wall_seconds must be in [1, 86400]")
        stream_payload = dict(payload)
        stream_payload["stream"] = True
        if self._uses_chat_transport:
            # Chat servers send aggregate usage after the final answer chunk.
            stream_payload["stream_options"] = {
                **stream_payload.get("stream_options", {}),
                "include_usage": True,
            }
        # Revalidate the opt-in external authority at the final transport
        # boundary, after any backend idle wait and before the generation clock.
        self._check_completion_dispatch_admission(cancel_check)
        started = time.monotonic()
        request_kwargs: dict[str, Any] = {
            "json": stream_payload,
            "timeout": (
                self.config.model.connect_timeout_seconds,
                token_timeout_seconds,
            ),
            "stream": True,
        }
        request_kwargs.update(self._request_headers_kwargs())
        url = completion_url(self.config.model.base_url, self.config.model.completion_endpoint)
        private_session: requests.Session | None = None
        if self.booked_transport is not None:
            response = self.booked_transport.stream(
                self.config, url, stream_payload, timeout=token_timeout_seconds,
                cancel_check=cancel_check)
        elif private_loopback_only or private_broker_admitted_only:
            parsed=urlparse(url)
            try:
                target=ipaddress.ip_address(parsed.hostname or "")
            except ValueError as exc:
                raise ModelClientError("Strict native inference requires verified numeric local/private address") from exc
            permitted_target=(target.is_loopback if private_loopback_only
                              else target.is_private and not target.is_link_local
                                   and not target.is_unspecified and not target.is_multicast)
            if (parsed.scheme!="http" or not permitted_target
                    or parsed.username or parsed.password or parsed.query or parsed.fragment
                    or not parsed.port):
                raise ModelClientError("Strict native inference requires verified numeric local/private address")
            private_session=requests.Session()
            private_session.trust_env=False
            try:
                response=private_session.post(url,**request_kwargs,allow_redirects=False)
            except BaseException:
                private_session.close()
                raise
        elif backend_monitor is not None:
            response = NativeCompletionResponse(url, stream_payload,
                headers=request_kwargs.get("headers"), connect_timeout=self.config.model.connect_timeout_seconds)
        else:
            # Providers without verified activity telemetry retain the bounded
            # transport fallback. Native inference uses observed activity instead.
            response = self._post(url, **request_kwargs)
        cancel_observed = threading.Event()
        fail_safe_observed = threading.Event()
        hard_deadline_observed = threading.Event()
        stop_watcher = threading.Event()
        watcher: threading.Thread | None = None
        last_model_activity = [started]
        deadline_observed_seconds: float | None = None
        transport_at_deadline: BookedGenerationTransportObservation | None = None
        response_headers_observed = False
        content_parts: list[str] = []
        # Collect provider native tool identity only as source evidence.
        # Default SWAAG action tools still come from validated JSON schema
        # content; no native function-call execution adapter is enabled.
        native_tool_calls = NativeToolCallAccumulator()
        last_body: dict[str, Any] = {}
        completion_events = 0
        reported_tokens = 0
        backend_prompt_tokens: int | None = None
        backend_completion_tokens: int | None = None
        first_token_seconds: float | None = None
        first_native_fragment_seconds: float | None = None
        prompt_tokens_source: str | None = None
        completion_tokens_source = "stream_event_count"
        finish_reason: str | None = None
        native_stream_done_received = False
        chat_usage: dict[str, Any] | None = None

        def booked_observation() -> BookedGenerationTransportObservation | None:
            return response.observation() if self.booked_transport is not None else None

        def deadline_error() -> ModelGenerationWallTimeout:
            # Called only after the watcher observed its configured deadline.
            assert deadline_observed_seconds is not None
            return ModelGenerationWallTimeout(
                f"Generation exceeded absolute {hard_generation_seconds:.1f}s wall deadline; "
                "the incomplete model output is not a committed action",
                observation=GenerationDeadlineObservation(
                    configured_seconds=hard_generation_seconds,
                    deadline_observed_seconds=deadline_observed_seconds,
                    failure_elapsed_seconds=round(time.monotonic() - started, 3),
                    response_headers_observed=response_headers_observed,
                    content_fragments_observed=completion_events,
                    first_content_seconds=first_token_seconds,
                    first_native_fragment_seconds=first_native_fragment_seconds,
                    backend_prompt_tokens_observed=backend_prompt_tokens,
                    backend_completion_tokens_observed=backend_completion_tokens,
                    stream_terminator_observed=native_stream_done_received,
                ),
                transport_observation=booked_observation(),
                transport_at_deadline=transport_at_deadline,
            )

        # The watcher is mandatory even for unsupported backends: native
        # progress can continue indefinitely without ever closing JSON output.
        if hard_generation_seconds > 0:
            def watch_for_cancel() -> None:
                nonlocal deadline_observed_seconds, transport_at_deadline
                last_observation = 0.0
                while not stop_watcher.wait(max(0.005, float(cancel_poll_seconds))):
                    elapsed = time.monotonic() - started
                    if elapsed >= hard_generation_seconds:
                        deadline_observed_seconds = round(elapsed, 3)
                        # Capture the actual local phase before interrupting the
                        # transport. Final cleanup may observe a later phase.
                        transport_at_deadline = booked_observation()
                        hard_deadline_observed.set()
                        shutdown = getattr(getattr(response, "raw", None), "shutdown", None)
                        if callable(shutdown):
                            try:
                                shutdown()
                            except (OSError, RuntimeError, ValueError):
                                pass
                        else:
                            close = getattr(response, "close", None)
                            if callable(close):
                                close()
                        return
                    try:
                        should_cancel = bool(cancel_check()) if cancel_check is not None else False
                    except Exception:
                        should_cancel = False
                    if should_cancel:
                        cancel_observed.set()
                        shutdown = getattr(getattr(response, "raw", None), "shutdown", None)
                        if callable(shutdown):
                            try:
                                shutdown()
                                return
                            except (OSError, RuntimeError, ValueError):
                                pass
                        close = getattr(response, "close", None)
                        if callable(close):
                            close()
                        return
                    if backend_monitor is not None:
                        now = time.monotonic()
                        try:
                            snapshot = backend_monitor.snapshot()
                        except Exception:
                            snapshot = {"supported": False, "state": "observation_failed",
                                        "service_availability": "unknown", "stale": True}
                        progress_age = snapshot.get("progress_age_seconds")
                        if (
                            snapshot.get("supported")
                            and not snapshot.get("stale")
                            and isinstance(progress_age, (int, float))
                            and not isinstance(progress_age, bool)
                            and progress_age >= 0
                        ):
                            last_model_activity[0] = max(
                                last_model_activity[0], now - float(progress_age)
                            )
                        if now - last_model_activity[0] >= fail_safe_timeout_seconds:
                            fail_safe_observed.set()
                            shutdown = getattr(getattr(response, "raw", None), "shutdown", None)
                            if callable(shutdown):
                                try:
                                    shutdown()
                                except (OSError, RuntimeError, ValueError):
                                    pass
                            else:
                                close = getattr(response, "close", None)
                                if callable(close):
                                    close()
                            return
                        if progress_callback is not None and now - last_observation >= 1.0:
                            last_observation = now
                            try:
                                publish_progress({
                                    "backend_activity": snapshot,
                                    "elapsed_seconds": now - started,
                                    "fail_safe_timeout_seconds": fail_safe_timeout_seconds,
                                    "timeout_policy": "observed_local_activity_with_fail_safe_backstop",
                                })
                            except Exception:
                                pass
            watcher = threading.Thread(target=watch_for_cancel, name="swaag-model-observer", daemon=True)
            watcher.start()
        try:
            if self.booked_transport is not None or isinstance(response, NativeCompletionResponse):
                response.open()
            response_headers_observed = True
            response.raise_for_status()
        except requests.HTTPError as exc:
            try:
                response_body = response.text
                detail = _http_error_detail(response, text=response_body)
            except Exception as body_error:
                if cancel_observed.is_set():
                    raise ModelCallPreempted("model call preempted while reading error response") from body_error
                raise
            finally:
                stop_watcher.set()
                if watcher is not None:
                    watcher.join()
                close = getattr(response, "close", None)
                if callable(close):
                    close()
            if private_session is not None:
                private_session.close()
            if cancel_observed.is_set():
                raise ModelCallPreempted("model call preempted while reading error response") from exc
            raise ModelHTTPError(
                f"{exc} :: {detail}",
                response_body=response_body,
                request=(
                    exc.request
                    if exc.request is not None
                    else getattr(response, "request", None)
                ),
                response=(exc.response if exc.response is not None else response),
            ) from exc
        except Exception as exc:
            stop_watcher.set()
            response.close()
            if private_session is not None:
                private_session.close()
            if watcher is not None:
                watcher.join()
            if hard_deadline_observed.is_set():
                raise deadline_error() from exc
            if fail_safe_observed.is_set():
                raise requests.ReadTimeout(
                    f"No trustworthy native backend or streamed model progress for {fail_safe_timeout_seconds:.1f} seconds"
                ) from exc
            if cancel_observed.is_set():
                raise ModelCallPreempted("model call preempted before streamed headers") from exc
            if isinstance(exc, (OSError, TimeoutError)):
                raise requests.ConnectionError(str(exc)) from exc
            raise
        # SSE is UTF-8 even when requests infers Latin-1 for text/event-stream.
        # Set the incremental decoder before consuming chunks so split multibyte
        # characters and providers without a charset retain their exact text.
        response.encoding = "utf-8"
        try:
            # Opening the helper/connection can return after the watcher
            # has reached its deadline. Do not start reading that body.
            if hard_deadline_observed.is_set():
                raise deadline_error()
            for raw_line in response.iter_lines(decode_unicode=True):
                if hard_deadline_observed.is_set():
                    raise deadline_error()
                if cancel_observed.is_set():
                    raise ModelCallPreempted("model call preempted for communication")
                if not raw_line:
                    continue
                line = raw_line.strip()
                # Server-Sent Events permit comment/keepalive lines beginning with
                # a colon. llama.cpp/proxies may emit bare ':' heartbeats while
                # long constrained generations are in flight; these are transport
                # metadata, not completion payloads.
                if line.startswith(":"):
                    continue
                if line.startswith("data:"):
                    line = line[5:].strip()
                if line == "[DONE]":
                    native_stream_done_received = True
                    break
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ModelStreamProtocolError(f"Unexpected streamed completion line: {raw_line!r}",
                                                   transport_observation=booked_observation()) from exc
                if not isinstance(item, dict):
                    raise ModelStreamProtocolError(f"Unexpected streamed completion item: {item!r}",
                                                   transport_observation=booked_observation())
                if item.get("error"):
                    raise ModelStreamProtocolError(f"Streamed completion failed: {item['error']!r}",
                                                   transport_observation=booked_observation())
                last_body = item
                try:
                    native_tool_calls.add(item)
                    if native_tool_calls.saw_any and first_native_fragment_seconds is None:
                        first_native_fragment_seconds = round(time.monotonic()-started,3)
                except NativeToolCallProtocolError as exc:
                    failure = ModelNativeToolResponseUnsupported(
                        detail="malformed_provider_native_tool_stream"
                    )
                    failure.original_native_fragments = native_tool_calls.validated_native_fragments
                    raise failure from exc
                finish_reason = _completion_finish_reason(item) or finish_reason
                usage = item.get("usage")
                if isinstance(usage, dict):
                    chat_usage = usage
                piece = _completion_piece(item)
                token_count_changed = False
                if piece:
                    content_parts.append(piece)
                    completion_events += 1
                    if first_token_seconds is None:
                        first_token_seconds = round(time.monotonic() - started, 3)
                    token_count_changed = True
                raw_evaluated = _nonnegative_token_count(item.get("tokens_evaluated"))
                evaluated_source = "tokens_evaluated"
                if raw_evaluated is None and isinstance(usage, dict):
                    raw_evaluated = _nonnegative_token_count(usage.get("prompt_tokens"))
                    evaluated_source = "usage.prompt_tokens"
                if raw_evaluated is not None:
                    if backend_prompt_tokens != raw_evaluated:
                        backend_prompt_tokens = raw_evaluated
                        token_count_changed = True
                    prompt_tokens_source = evaluated_source
                raw_predicted = _nonnegative_token_count(item.get("tokens_predicted"))
                predicted_source = "tokens_predicted"
                if raw_predicted is None and isinstance(usage, dict):
                    raw_predicted = _nonnegative_token_count(usage.get("completion_tokens"))
                    predicted_source = "usage.completion_tokens"
                if raw_predicted is not None:
                    if backend_completion_tokens != raw_predicted:
                        backend_completion_tokens = raw_predicted
                        token_count_changed = True
                    completion_tokens_source = predicted_source
                    reported_tokens = raw_predicted
                elif backend_completion_tokens is None and completion_events > reported_tokens:
                    reported_tokens = completion_events
                if token_count_changed:
                    # Only semantic/model progress resets the native deadlock backstop.
                    # SSE separators, comments, and transport keepalives prove that the
                    # socket is alive, not that inference is advancing.
                    last_model_activity[0] = time.monotonic()
                if token_count_changed and progress_callback is not None:
                    elapsed = max(time.monotonic() - started, 1e-9)
                    publish_progress(
                        {
                            "completion_tokens": reported_tokens,
                            "backend_prompt_tokens": backend_prompt_tokens,
                            "backend_completion_tokens": backend_completion_tokens,
                            "completion_tokens_source": completion_tokens_source,
                            "prompt_tokens_source": prompt_tokens_source,
                            "elapsed_seconds": round(elapsed, 3),
                            "tokens_per_second": round(reported_tokens / elapsed, 3),
                            "first_token_seconds": first_token_seconds,
                            "token_timeout_seconds": token_timeout_seconds,
                        }
                    )
                if item.get("stop"):
                    break
        except requests.Timeout as exc:
            if hard_deadline_observed.is_set():
                raise deadline_error() from exc
            if fail_safe_observed.is_set():
                raise requests.ReadTimeout(
                    f"No trustworthy native backend or streamed model progress for {fail_safe_timeout_seconds:.1f} seconds"
                ) from exc
            if cancel_observed.is_set():
                raise ModelCallPreempted("model call preempted for communication") from exc
            raise requests.ReadTimeout(f"No streamed model token/event for {token_timeout_seconds:.1f} seconds") from exc
        except (requests.RequestException, OSError, ValueError) as exc:
            if hard_deadline_observed.is_set():
                raise deadline_error() from exc
            if fail_safe_observed.is_set():
                raise requests.ReadTimeout(
                    f"No trustworthy native backend or streamed model progress for {fail_safe_timeout_seconds:.1f} seconds"
                ) from exc
            if cancel_observed.is_set():
                raise ModelCallPreempted("model call preempted for communication") from exc
            raise
        except Exception as exc:
            if hard_deadline_observed.is_set():
                raise deadline_error() from exc
            if fail_safe_observed.is_set():
                raise requests.ReadTimeout(
                    f"No trustworthy native backend or streamed model progress for {fail_safe_timeout_seconds:.1f} seconds"
                ) from exc
            # Closing a live urllib3 stream can surface transport-internal
            # exceptions outside requests' public hierarchy. Once cancellation
            # is observed, the close-induced exception is a preemption outcome.
            if cancel_observed.is_set():
                raise ModelCallPreempted("model call preempted for communication") from exc
            raise
        finally:
            stop_watcher.set()
            if watcher is not None:
                watcher.join()
            close = getattr(response, "close", None)
            if callable(close):
                close()
            if private_session is not None:
                private_session.close()
        if hard_deadline_observed.is_set():
            raise deadline_error()
        if fail_safe_observed.is_set():
            raise requests.ReadTimeout(
                f"No trustworthy native backend or streamed model progress for {fail_safe_timeout_seconds:.1f} seconds"
            )
        if cancel_observed.is_set():
            raise ModelCallPreempted("model call preempted for communication")
        if native_tool_calls.saw_any or finish_reason == "tool_calls":
            # Do not silently drop native tool-call IDs, interpolate guessed
            # provider IDs or use a JSON-content action as a matching call.
            # The unsupported provider response is a sent model effect, so
            # automatic retries are forbidden by the runtime. Preserve exact
            # provider IDs/arguments privately for future adapter audits.
            try:
                completed_native_calls = native_tool_calls.finish()
            except NativeToolCallProtocolError as exc:
                failure = ModelNativeToolResponseUnsupported(
                    detail="incomplete_provider_native_tool_stream"
                )
                failure.original_native_fragments = native_tool_calls.validated_native_fragments
                raise failure from exc
            failure = ModelNativeToolResponseUnsupported(
                calls=completed_native_calls,
                detail="provider_tool_calls_without_native_action_contract",
            )
            failure.original_native_fragments = native_tool_calls.validated_native_fragments
            failure.native_finish_reason = finish_reason
            failure.native_stream_done_received = native_stream_done_received
            failure.native_prompt_tokens_reported = backend_prompt_tokens
            failure.native_completion_tokens_reported = backend_completion_tokens
            failure.native_first_fragment_seconds = first_native_fragment_seconds
            failure.native_transport_elapsed_seconds = round(time.monotonic()-started,3)
            failure.native_prompt_tokens_source = prompt_tokens_source
            failure.native_completion_tokens_source = (
                completion_tokens_source if backend_completion_tokens is not None else None
            )
            raise failure
        if require_sse_done and not native_stream_done_received:
            raise ModelStreamProtocolError(
                "Native final-answer response stream ended without a verified [DONE] marker",
                transport_observation=booked_observation(),
            )
        if not content_parts and "content" not in last_body and not _chat_content(last_body):
            raise ModelStreamProtocolError(f"Streamed completion response missing content: {last_body!r}",
                                           transport_observation=booked_observation())
        elapsed_seconds = round(time.monotonic() - started, 3)
        body = dict(last_body)
        body["content"] = "".join(content_parts) or _chat_content(last_body)
        body["stream"] = True
        if self.booked_transport is not None:
            # Nonsecret identity only. Native gateway accounting is checked
            # independently; this is the application's actual request scope.
            body["core_q4_booking"] = self.booked_transport.evidence()
            body["core_q4_transport_observation"] = asdict(booked_observation())
        body["token_timeout_seconds"] = token_timeout_seconds
        body["timeout_policy"] = (
            "observed_local_activity_with_fail_safe_backstop"
            if backend_monitor is not None else "provider_transport_timeout"
        )
        if backend_monitor is not None:
            body["fail_safe_timeout_seconds"] = fail_safe_timeout_seconds
            body["backend_activity"] = backend_monitor.snapshot()
        if chat_usage is not None:
            body["usage"] = chat_usage
        body["finish_reason"] = finish_reason
        body["prompt_tokens_source"] = prompt_tokens_source
        body["completion_tokens_source"] = completion_tokens_source
        completion_tokens = (
            backend_completion_tokens
            if backend_completion_tokens is not None else reported_tokens
        )
        tokens_per_second = round(completion_tokens / max(elapsed_seconds, 1e-9), 3) if completion_tokens else 0.0
        body["elapsed_seconds"] = elapsed_seconds
        body["tokens_per_second"] = tokens_per_second
        body["first_token_seconds"] = first_token_seconds
        return CompletionResult(
            text=str(body.get("content", "")),
            raw_request=stream_payload,
            raw_response=body,
            prompt_tokens=backend_prompt_tokens,
            completion_tokens=completion_tokens,
            finish_reason=finish_reason,
            elapsed_seconds=elapsed_seconds,
            tokens_per_second=tokens_per_second,
            first_token_seconds=first_token_seconds,
        )

    def complete(
        self,
        prompt: str,
        *,
        max_tokens: int,
        contract: ContractSpec,
        temperature: float | None = None,
        kind: str = "answer",
        live_mode: bool = False,
        messages: list[dict[str, str]] | None = None,
    ) -> CompletionResult:
        resolved_contract, policy = self.resolve_contract(
            contract,
            kind=kind,
            prompt=prompt,
            max_tokens=max_tokens,
            live_mode=live_mode,
        )
        request = self.build_completion_request(
            prompt,
            max_tokens=max_tokens,
            contract=resolved_contract,
            temperature=temperature,
            messages=messages,
        )
        return self.send_completion(request, timeout_seconds=policy.effective_timeout_seconds)


def _http_error_detail(
    response: requests.Response,
    *,
    text: str | None = None,
) -> str:
    raw_text = response.text if text is None else text
    stripped = raw_text.strip()
    if not stripped:
        return f"http_status={response.status_code}"
    try:
        payload = json.loads(raw_text)
    except ValueError:
        payload = None
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
            error_type = str(error.get("type", "")).strip()
            message = str(error.get("message", "")).strip()
            parts = [part for part in (f"http_status={response.status_code}", error_type, message) if part]
            detail = " | ".join(parts)
        else:
            detail = f"http_status={response.status_code} | body={stripped}"
    else:
        detail = f"http_status={response.status_code} | body={stripped}"
    single_line = " ".join(detail.splitlines()).strip()
    if len(single_line) <= 400:
        return single_line
    return (
        single_line[:400]
        + f" [bounded preview; exact_body_chars={len(raw_text)}]"
    )


def _nonnegative_token_count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _completion_piece(item: dict[str, Any]) -> str:
    if "content" in item:
        return str(item.get("content", ""))
    choices = item.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0]
    if not isinstance(first, dict):
        return ""
    delta = first.get("delta")
    if isinstance(delta, dict) and isinstance(delta.get("content"), str):
        return str(delta["content"])
    message = first.get("message")
    if isinstance(message, dict) and isinstance(message.get("content"), str):
        return str(message["content"])
    return ""


def _chat_content(item: dict[str, Any]) -> str:
    choices = item.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0]
    if not isinstance(first, dict):
        return ""
    message = first.get("message")
    if isinstance(message, dict) and isinstance(message.get("content"), str):
        return str(message["content"])
    return ""


def _completion_finish_reason(body: dict[str, Any]) -> str | None:
    if body.get("truncated") is True:
        return "context_overflow"
    stop_type = str(body.get("stop_type", "")).strip().lower()
    if stop_type == "limit":
        return "length"
    if stop_type in {"eos", "word"}:
        return "stop"
    choices = body.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        reason = choices[0].get("finish_reason")
        if isinstance(reason, str) and reason.strip():
            return reason.strip()
    return "stop" if body.get("stop") else None
