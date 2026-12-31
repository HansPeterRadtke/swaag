"""Explicit, bounded SWAAG-core use of the enrolled Thor Q4 resident.

The installed Infra SharedBooking owns admission, private request authorization,
and release. This module never obtains, stores or prints its bearer itself.
Ordinary SWAAG and the dedicated Voice service do not enter this scope.
"""
from __future__ import annotations

import errno
import http.client
import json
import math
import os
import re
import secrets
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from importlib import resources
from urllib.parse import urlsplit

PROJECT = "owner-20261128-swaag-core"
RESOURCE = "thor/resident-qwen-q4"
MANAGED_CPU = "nitro/managed-jobs"
BASE = "http://10.8.0.7:14829"
ALIAS = "qwen38-q4-default"
HELPER = Path("/opt/infra-resource-broker/client-runtime/current/resource_broker_shared_client.py")
METADATA = {"GET": {"/v1/models", "/props", "/health", "/v1/health"},
            "POST": {"/tokenize", "/apply-template"}}
MAX_METADATA_BYTES = 16 * 1024 * 1024
_ACTIVE = None
_SCOPE_LOCK = threading.RLock()


def current_transport():
    with _SCOPE_LOCK:
        return _ACTIVE


def _installed_factory():
    # Fixed installed helper only; no fallback to arbitrary module search.
    path = HELPER.resolve(strict=True)
    root = HELPER.parent.parent.resolve(strict=True)
    if not path.is_relative_to(root / "releases") or path.name != HELPER.name:
        raise RuntimeError("Installed broker helper path unverified")
    for item in (path, path.parent, path.parent.parent, root):
        st = item.stat()
        if st.st_uid != 0 or st.st_mode & 0o022:
            raise RuntimeError("Installed broker helper ownership unverified")
    import importlib.util
    spec = importlib.util.spec_from_file_location("_swaag_core_infra_shared", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Installed broker helper unavailable")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.SharedBooking


@dataclass(frozen=True, slots=True)
class ManagedBundleBinding:
    """Explicit identity of a parent-owned, already admitted Nitro/Q4 bundle.

    This is not a request or credential. It cannot change a booking's scope,
    recover a denied operation, or transfer ownership of the parent job.
    """
    booking_id: str
    request_key: str
    generation: int

    def __post_init__(self):
        if (type(self.booking_id) is not str
                or re.fullmatch(r"bk_[a-f0-9]{32}", self.booking_id) is None
                or type(self.request_key) is not str
                or re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", self.request_key) is None
                or type(self.generation) is not int or self.generation <= 0):
            raise ValueError("Invalid managed bundle binding")

    def claims(self):
        return {MANAGED_CPU: "shared", RESOURCE: "shared"}


def _managed_bundle_factory(base, binding):
    """Use the installed helper's authorized direct response path.

    ProjectAPI get/credential are the existing broker operations. The
    caller owns the bundle lifecycle; this child issues neither request
    nor release, including on entry failure or an uncertain response.
    """
    class ManagedBundleBooking(base):
        def _verified_row(self):
            row = self.rpc("get", {"booking_id": binding.booking_id})
            spec = row.get("spec") if isinstance(row, dict) else None
            end = row.get("end_at") if isinstance(row, dict) else None
            if (not isinstance(spec, dict)
                    or row.get("id") != binding.booking_id
                    or row.get("project") != PROJECT
                    or row.get("request_key") != binding.request_key
                    or row.get("state") != "active"
                    or row.get("desired") not in (True, 1)
                    or type(row.get("generation")) is not int
                    or row["generation"] != binding.generation
                    or row.get("claims") != binding.claims()
                    or spec.get("options") != [binding.claims()]
                    or spec.get("preemptible") is not False
                    or row.get("preemptible") not in (False, 0)
                    or row.get("resource_withdrawals", [])
                    or row.get("blockers", [])
                    or type(end) not in (int, float)
                    or not math.isfinite(end) or self.clock() >= end
                    or (self.args is not None and end != self.args["end_at"])):
                raise RuntimeError("managed_bundle_binding_unverified")
            return row

        def __enter__(self):
            if self.entered:
                raise RuntimeError("booking_context_not_reusable")
            self.entered = True
            self._bundle_detached = False
            # A fresh project-scoped read, not a local grant or a new request.
            try:
                row = self._verified_row()
            except BaseException:
                self._bundle_detached = True
                raise
            self.row = row
            self.id = binding.booking_id
            self.args = {"end_at": row["end_at"]}
            return self

        def credential(self):
            if (not self.entered or getattr(self, "_bundle_detached", True)
                    or self.id != binding.booking_id or self.row is None):
                raise RuntimeError("active_booking_required")
            # The broker issues a generation-bound credential and the
            # resident gate remains authoritative. Bracket credential
            # issuance with fresh reads so a rebound generation cannot be
            # presented as the originally attached identity. No token is
            # persisted or returned to the caller of response().
            phase = "binding_before_credential"
            try:
                self.row = self._verified_row()
                phase = "credential_issuance"
                token = super().credential()
                phase = "binding_after_credential"
                self.row = self._verified_row()
            except BaseException as exc:
                # A refusal or uncertain binding is terminal for this local
                # attachment. Never recover by opening another booking.
                self._bundle_detached = True
                if (isinstance(exc, Exception) and len(exc.args) == 1
                        and type(exc.args[0]) is str and exc.args[0] == "control_unverified"):
                    # The exact locally invoked stage is known even if the
                    # helper hides the remote reason. Keep only a fixed stage
                    # and allowlisted cause kind, never the original reply.
                    raise _ManagedBundleControlFailure(
                        phase, _control_failure_kind(exc)) from None
                raise
            return token

        def close(self):
            self._bundle_detached = True
            # Do not release or drain the parent's CPU/model allocation.
            # None explicitly means no child release was attempted.
            return None

        def __exit__(self, *_):
            self.close()

    return ManagedBundleBooking


# Exact, nonsecret reason codes emitted by the installed Infra helper.
# Unknown exceptions remain unverified; never forward arbitrary exception text.
_METADATA_CONTROL_CODES = frozenset({
    "active_booking_required", "service_credential_unverified",
    "local_control_no_new_privileges", "control_unverified",
    "unsupported_service_request", "booking_binding_unverified",
    "active_booking_unverified", "booking_scope_unverified",
    "booking_result_unverified", "control_packet_too_large",
    "managed_bundle_binding_unverified",
})


class _ManagedBundleControlFailure(RuntimeError):
    def __init__(self, phase, failure_kind):
        super().__init__("control_unverified")
        self.phase = phase
        self.failure_kind = failure_kind


def _control_failure_kind(exc):
    # The installed helper deliberately hides private subprocess replies.
    # Inspect only the type of its explicit cause, never the command, output,
    # stderr, exception text or the implicit exception context.
    cause = exc.__cause__
    if isinstance(cause, subprocess.TimeoutExpired):
        kind = "subprocess_timeout"
    elif isinstance(cause, json.JSONDecodeError):
        kind = "response_json_invalid"
    elif isinstance(cause, UnicodeError):
        kind = "response_encoding_invalid"
    elif isinstance(cause, OSError):
        kind = "os_error"
    elif isinstance(cause, subprocess.SubprocessError):
        kind = "subprocess_error"
    elif isinstance(cause, (ValueError, TypeError)):
        kind = "value_or_type_error"
    else:
        # The helper also uses this opaque code for nonzero exit, oversized
        # reply or an invalid envelope. Do not infer which occurred.
        kind = "unclassified"
    return kind


def _metadata_control_observation(exc, elapsed_seconds):
    from swaag.model import MetadataControlObservation
    if type(exc) is _ManagedBundleControlFailure:
        return MetadataControlObservation(
            exc.failure_kind, elapsed_seconds, control_phase=exc.phase)
    return MetadataControlObservation(_control_failure_kind(exc), elapsed_seconds)


def _metadata_failure(exc, method, path, *, elapsed_seconds):
    from swaag.model import ModelQ4MetadataError
    code = exc.args[0] if len(exc.args) == 1 and type(exc.args[0]) is str else None
    status = None
    reason = "metadata_unverified"
    if code in _METADATA_CONTROL_CODES:
        reason = code
    elif (isinstance(code, str) and code.startswith("service_http_")
          and len(code) == len("service_http_") + 3
          and code[-3:].isascii() and code[-3:].isdigit()):
        candidate = int(code[-3:])
        if 100 <= candidate <= 599 and not 200 <= candidate < 300:
            reason, status = "service_http_refused", candidate
    elif code == "service_response_unverified" or isinstance(exc, (OSError, http.client.HTTPException)):
        reason = "service_response_unverified"
        cause = exc.__cause__ if code == "service_response_unverified" else exc
        if isinstance(cause, socket.gaierror):
            reason = "transport_name_resolution"
        elif isinstance(cause, TimeoutError):
            reason = "transport_timeout"
        elif isinstance(cause, ConnectionRefusedError):
            reason = "transport_connection_refused"
        elif isinstance(cause, OSError) and cause.errno in {errno.ENETUNREACH, errno.EHOSTUNREACH}:
            reason = "transport_unreachable"
        elif isinstance(cause, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)):
            reason = "transport_connection_interrupted"
        elif isinstance(cause, http.client.HTTPException):
            reason = "transport_protocol_unverified"
    observation = (_metadata_control_observation(exc, elapsed_seconds)
                   if reason == "control_unverified" else None)
    return ModelQ4MetadataError(method=method, path=path, reason_code=reason,
                                http_status=status, control_observation=observation)


class _Buffered:
    def __init__(self, raw: bytes, status: int, method: str, path: str):
        self.body = raw
        self.status_code = status
        self.encoding = "utf-8"
        self.method, self.path = method, path

    def _error(self, reason):
        from swaag.model import ModelQ4MetadataError
        return ModelQ4MetadataError(method=self.method, path=self.path,
                                    reason_code=reason)

    @property
    def text(self):
        try:
            return self.body.decode(self.encoding)
        except UnicodeDecodeError:
            raise self._error("metadata_invalid_encoding") from None

    def json(self):
        def unique_pairs(pairs):
            obj = {}
            for key, value in pairs:
                if key in obj:
                    raise ValueError("Duplicate metadata field")
                obj[key] = value
            return obj

        def finite_float(value):
            result = float(value)
            if not math.isfinite(result):
                raise ValueError("Nonfinite metadata number")
            return result

        def invalid_constant(_):
            raise ValueError("Nonfinite metadata number")

        try:
            return json.loads(self.body, object_pairs_hook=unique_pairs,
                              parse_float=finite_float, parse_constant=invalid_constant)
        except (ValueError, UnicodeDecodeError, RecursionError):
            raise self._error("metadata_invalid_json") from None

    def raise_for_status(self):
        # SharedBooking has already refused every non-2xx response.
        if not 200 <= self.status_code < 300:
            raise self._error("metadata_status_unverified")

    def close(self):
        pass


class _Stream:
    """Expose the existing SSE parser to one admitted streaming response.

    The helper's connection factory captures only the socket lifecycle, never
    private authorization headers. Cancellation closes the exact own socket.
    """
    def __init__(self, owner, path, body, timeout, cancel_check):
        self.owner = owner
        self.path, self.body, self.timeout = path, body, timeout
        self.cancel_check = cancel_check
        self.raw = self
        self.encoding = "utf-8"
        self.request = None
        self.status_code = 0
        self.response = None
        self._manager = None
        self._socket = None
        self._canceled = threading.Event()
        self._closed = False
        self._started = time.monotonic()
        self._observation_lock = threading.Lock()
        self._phase_times = {}
        self._http_status = None
        self._failure_kind = None
        self._control_failure_kind = None
        self._control_phase = None

    def _phase(self, name, status=None):
        # Never inspect request arguments or response headers. Hold the lock
        # only for this short local observation, not during network I/O.
        with self._observation_lock:
            self._phase_times.setdefault(name, round(time.monotonic() - self._started, 6))
            if type(status) is int and 100 <= status <= 599:
                self._http_status = status

    def observation(self):
        from swaag.model import BookedGenerationTransportObservation
        with self._observation_lock:
            return BookedGenerationTransportObservation(
                elapsed_seconds=round(time.monotonic() - self._started, 6),
                http_status=self._http_status, failure_kind=self._failure_kind,
                control_failure_kind=self._control_failure_kind,
                control_phase=self._control_phase, **self._phase_times,
            )

    def _observe_failure(self, error):
        # Reuse the helper's existing bounded reason-code classification;
        # never keep the exception text, cause data, command, or response.
        diagnostic = _metadata_failure(
            error, "POST", self.path,
            elapsed_seconds=round(time.monotonic() - self._started, 6),
        )
        with self._observation_lock:
            self._failure_kind = ("other_unverified" if diagnostic.reason_code == "metadata_unverified"
                                  else diagnostic.reason_code)
            self._control_failure_kind = (
                diagnostic.control_observation.failure_kind
                if diagnostic.control_observation is not None else None
            )
            self._control_phase = (
                diagnostic.control_observation.control_phase
                if diagnostic.control_observation is not None else None
            )

    def _check_pre_dispatch_cancellation(self):
        from swaag.preemption import ModelCallPreempted
        if self._canceled.is_set() or (self.cancel_check is not None and self.cancel_check()):
            self._canceled.set()
            raise ModelCallPreempted("Canceled before booked generation")

    def connection(self, host, port, timeout):
        # The helper may have spent time obtaining its current authorization.
        # A cancellation during that phase must not create a new connection.
        self._check_pre_dispatch_cancellation()
        stream = self

        class Connection(http.client.HTTPConnection):
            def request(self, *args, **kwargs):
                # This check precedes the request-start observation and all
                # native HTTP activity. Do not infer no-send after that point.
                stream._check_pre_dispatch_cancellation()
                stream._phase("request_started_seconds")
                result = super().request(*args, **kwargs)
                stream._phase("request_returned_seconds")
                return result

            def connect(self):
                stream._phase("connect_started_seconds")
                super().connect()
                stream._socket = self.sock
                stream._phase("connect_returned_seconds")
                if stream._canceled.is_set():
                    stream.shutdown()
                    self.close()
                    raise OSError("Canceled booked connection before dispatch")

            def getresponse(self):
                stream._phase("response_wait_started_seconds")
                response = super().getresponse()
                stream._phase("headers_seconds", response.status)
                return response

        stream._phase("connection_factory_seconds")
        return Connection(host, port, timeout=timeout)

    def open(self):
        from swaag.model import ModelInferenceEffectUncertainError
        from swaag.preemption import ModelCallPreempted
        self._check_pre_dispatch_cancellation()
        self.owner._start(self)
        try:
            # Admission may wait on an in-progress metadata request's lock.
            # Recheck after acquisition and release the exact stream ownership
            # even if the cancellation callback itself fails.
            self._check_pre_dispatch_cancellation()
        except BaseException:
            self.owner._finish(self)
            raise
        try:
            self._phase("helper_started_seconds")
            self._manager = self.owner.booking.response(
                self.path, self.body, method="POST", timeout=self.timeout)
            self.response = self._manager.__enter__()
            self.status_code = self.response.status
            self._phase("helper_response_seconds", self.status_code)
        except BaseException as exc:
            self._observe_failure(exc)
            self._manager = None
            self.owner._finish(self)
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            if self._canceled.is_set():
                raise ModelCallPreempted("Booked generation interrupted") from None
            # The helper can refuse before sending or lose a sent response.
            # Do not infer no-send status or repeat a generation.
            raise ModelInferenceEffectUncertainError(
                "Booked generation refused or unverified; not replayed",
                transport_observation=self.observation(),
            ) from None

    def raise_for_status(self):
        if not 200 <= self.status_code < 300:
            raise RuntimeError("Unexpected booked generation status")

    @property
    def text(self):
        return self.response.read(MAX_METADATA_BYTES).decode("utf-8")

    def iter_lines(self, *, decode_unicode=False):
        while True:
            try:
                line = self.response.readline(MAX_METADATA_BYTES + 1)
            except Exception as exc:
                from swaag.model import ModelInferenceEffectUncertainError
                self._observe_failure(exc)
                raise ModelInferenceEffectUncertainError(
                    "Booked generation stream read failed; not replayed",
                    transport_observation=self.observation(),
                ) from None
            if not line:
                return
            if len(line) > MAX_METADATA_BYTES:
                from swaag.model import ModelStreamProtocolError
                raise ModelStreamProtocolError("Booked stream line exceeds bound",
                                               transport_observation=self.observation())
            yield line.decode("utf-8") if decode_unicode else line

    def shutdown(self):
        self._canceled.set()
        if self._socket is not None:
            try:
                self._socket.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.shutdown()
        try:
            if self._manager is not None:
                self._manager.__exit__(None, None, None)
        finally:
            self.owner._finish(self)


@dataclass(slots=True)
class _MetadataAttempt:
    """Local milestones of one actual existing helper invocation, no payloads."""
    start_ns: int
    lock_wait_ns: int
    factory_ns: int | None = None
    factory_count: int = 0
    response_ns: int | None = None
    completed: bool = False


class _MetadataTimingScope:
    """Bounded fixed-route aggregates, not provider or credential authority."""
    def __init__(self):
        self.started_ns = time.monotonic_ns()
        self.elapsed_ns = None
        self.rows = {}

    def record(self, method, path, attempt, end_ns):
        key = (method, path)
        row = self.rows.setdefault(key, {
            "method": method, "path": path, "attempts": 0,
            "transport_completed": 0, "lock_wait_ns": 0,
            "helper_elapsed_ns": 0, "factory_observed": 0,
            "response_observed": 0, "complete_phase_observations": 0,
            "complete_phase_elapsed_ns": 0, "before_connection_factory_ns": 0,
            "connection_factory_to_response_ns": 0, "response_to_exit_ns": 0,
        })
        elapsed = end_ns - attempt.start_ns
        row["attempts"] += 1
        row["transport_completed"] += int(attempt.completed)
        row["lock_wait_ns"] += attempt.lock_wait_ns
        row["helper_elapsed_ns"] += elapsed
        row["factory_observed"] += int(attempt.factory_count > 0)
        row["response_observed"] += int(attempt.response_ns is not None)
        if (attempt.factory_count == 1 and attempt.factory_ns is not None
                and attempt.response_ns is not None
                and attempt.start_ns <= attempt.factory_ns <= attempt.response_ns <= end_ns):
            row["complete_phase_observations"] += 1
            row["complete_phase_elapsed_ns"] += elapsed
            row["before_connection_factory_ns"] += attempt.factory_ns - attempt.start_ns
            row["connection_factory_to_response_ns"] += attempt.response_ns - attempt.factory_ns
            row["response_to_exit_ns"] += end_ns - attempt.response_ns

    def finish(self):
        self.elapsed_ns = time.monotonic_ns() - self.started_ns

    def snapshot(self):
        if self.elapsed_ns is None:
            raise RuntimeError("Metadata timing scope is still active")
        return {"schema": "booked_metadata_timing_v1",
                "scope_elapsed_ns": self.elapsed_ns,
                "routes": [dict(row) for _, row in sorted(self.rows.items())]}


class CoreQ4Transport:
    def __init__(self, *, factory=None, request_key=None, duration_seconds=1800,
                 managed_bundle: ManagedBundleBinding | None = None, project=PROJECT):
        if managed_bundle is not None:
            if type(managed_bundle) is not ManagedBundleBinding:
                raise ValueError("Invalid managed bundle binding")
            if request_key is not None and request_key != managed_bundle.request_key:
                raise ValueError("Managed bundle request identity differs")
            request_key = managed_bundle.request_key
        if not isinstance(project, str) or not project.startswith("owner-"):
            raise ValueError("Invalid broker project identity")
        self.project = project
        self.factory = factory
        self.managed_bundle = managed_bundle
        self.request_key = request_key
        self.duration_seconds = duration_seconds
        self.booking = None
        self._lock = threading.RLock()
        self._metadata_timing_local = threading.local()
        self._stream = None
        self._entered = False
        self._release_state = None
        self._admission_elapsed_seconds = None
        self._verified_context_limit = None

    def validate_config(self, config):
        m, c = config.model, config.context
        if (m.core_q4_required is not True or m.base_url.rstrip("/") != BASE + "/v1"
                or m.profile_name != ALIAS or m.model_identity != ALIAS
                or m.provider_name != "llama.cpp" or m.completion_endpoint != "/chat/completions"
                or m.tokenize_endpoint != "/tokenize" or m.api_key_env
                or m.remote_context_limit_fallback != 0 or m.cache_enabled
                or m.max_retries != 0 or m.llama_cpp_idle_slot_wait_seconds != 0
                or c.allow_estimate_fallback or config.communication.model_base_url
                or config.communication.model_routes):
            from swaag.model import ModelBackendSlotAdmissionError
            raise ModelBackendSlotAdmissionError("Core Q4 configuration conflicts with enrolled model/transport authority")

    def __enter__(self):
        global _ACTIVE
        with _SCOPE_LOCK:
            if _ACTIVE is not None or self._entered:
                raise RuntimeError("Core Q4 booking scope is not reentrant")
            self._entered = True
            factory = self.factory or _installed_factory()
            if self.managed_bundle is not None:
                factory = _managed_bundle_factory(factory, self.managed_bundle)
            self.booking = factory(self.project, "q4", request_key=self.request_key,
                                   duration_seconds=self.duration_seconds,
                                   connection_factory=self._connection)
            admission_started = time.monotonic()
            try:
                self.booking.__enter__()
            except BaseException:
                self._admission_elapsed_seconds = round(time.monotonic() - admission_started, 6)
                # The installed helper owns cleanup of an unsuccessful enter.
                # Preserve its observation; never issue a second release.
                self._release_state = getattr(self.booking, "release_state", None)
                raise
            self._admission_elapsed_seconds = round(time.monotonic() - admission_started, 6)
            try:
                row = self.booking.row
                if (self.booking.resource != RESOURCE or self.booking.project != self.project
                        or row.get("state") != "active"
                        or row.get("claims") != self._expected_claims()):
                    raise RuntimeError("Core Q4 active booking identity unverified")
                self._verified_context_limit = None
                _ACTIVE = self
            except BaseException:
                self._close_booking(*sys.exc_info())
                raise
        return self

    def _close_booking(self, *exc):
        try:
            self.booking.__exit__(*exc)
        except BaseException:
            self._release_state = "unverified"
            raise
        else:
            self._release_state = self.booking.release_state

    def __exit__(self, *exc):
        global _ACTIVE
        with self._lock:
            if self._stream is not None:
                raise RuntimeError("Cannot release a core booking while its response remains active")
            try:
                self._close_booking(*exc)
            finally:
                with _SCOPE_LOCK:
                    if _ACTIVE is self:
                        _ACTIVE = None

    def _expected_claims(self):
        return (self.managed_bundle.claims() if self.managed_bundle is not None
                else {RESOURCE: "shared"})

    def _lifecycle_evidence(self):
        if self.managed_bundle is None:
            return {}
        return {"booking_lifecycle": "parent_owned_managed_bundle",
                "local_detached": bool(getattr(self.booking, "_bundle_detached", False))}

    def evidence(self):
        if self.booking is None:
            raise RuntimeError("Core Q4 booking not initialized")
        row = self.booking.row
        return {"project": self.project, "resource": RESOURCE, "booking_id": self.booking.id,
                "admission_elapsed_seconds": self._admission_elapsed_seconds,
                "generation": row.get("generation"), "state": row.get("state"),
                "release_state": self._release_state, **self._lifecycle_evidence()}

    def cli_booking_observation(self):
        """Nonsecret lifecycle evidence, including failed/uncertain admission.

        A request key identifies reconciliation of the original attempt, not
        authorization to repeat it. No arbitrary helper rows are exposed.
        """
        booking = self.booking
        row = getattr(booking, "row", None)
        ident = getattr(booking, "id", None)
        bound = (
            isinstance(row, dict) and isinstance(ident, str)
            and re.fullmatch(r"bk_[a-f0-9]{32}", ident) is not None
            and getattr(booking, "project", None) == self.project
            and getattr(booking, "resource", None) == RESOURCE
            and getattr(booking, "key", None) == self.request_key
            and self.request_key is not None
            and row.get("id") == ident and row.get("project") == self.project
            and row.get("request_key") == self.request_key
            and row.get("claims") in ({}, self._expected_claims())
            and (self.managed_bundle is None
                 or (ident == self.managed_bundle.booking_id
                     and row.get("generation") == self.managed_bundle.generation))
        )
        state = row.get("state") if bound else None
        if not isinstance(state, str) or state not in _BOOKING_STATES:
            state = None
        generation = row.get("generation") if bound else None
        if type(generation) is not int or generation < 0:
            generation = None
        release = self._release_state
        if not isinstance(release, str) or release not in _BOOKING_STATES | {"unverified"}:
            release = None
        terminal = bool(bound and state in _TERMINAL_BOOKING_STATES
                        and release == state)
        return {
            "project": self.project, "resource": RESOURCE,
            "request_key": self.request_key,
            "booking_id": ident if bound else None,
            "admission_elapsed_seconds": self._admission_elapsed_seconds,
            "generation": generation, "state": state,
            "release_state": release,
            "lease_terminal_observed": terminal,
            **self._lifecycle_evidence(),
        }

    def reconcile_terminal_release(self, *, timeout_seconds=30, sleep=time.sleep):
        """Observe an already requested release without repeating its effects.

        The shared broker may acknowledge release as draining while its native
        quiescence monitor finishes. This is a bounded, read-only reconciliation
        of the exact booking; a failed/uncertain read never proves release.
        Parent-owned managed bundles must not be reconciled or released here.
        """
        if self.managed_bundle is not None or self.booking is None:
            return self.cli_booking_observation()
        observation = self.cli_booking_observation()
        if observation["lease_terminal_observed"] or observation["release_state"] != "draining":
            return observation
        rpc = getattr(self.booking, "rpc", None)
        checked = getattr(self.booking, "_checked", None)
        if not callable(rpc) or not callable(checked) or not observation["booking_id"]:
            return observation
        deadline = time.monotonic() + max(0, min(30, timeout_seconds))
        while True:
            try:
                row = checked(rpc("get", {"booking_id": observation["booking_id"]}))
            except (Exception, KeyboardInterrupt):
                return self.cli_booking_observation()
            if row.get("id") != observation["booking_id"] or row.get("generation") != observation["generation"]:
                return self.cli_booking_observation()
            if row.get("state") in _TERMINAL_BOOKING_STATES:
                self.booking.row = row
                self.booking.release_state = row["state"]
                self._release_state = row["state"]
                return self.cli_booking_observation()
            if row.get("state") != "draining" or time.monotonic() >= deadline:
                return self.cli_booking_observation()
            sleep(min(1, max(0, deadline - time.monotonic())))

    def _connection(self, host, port, timeout):
        if (host, port) != ("10.8.0.7", 14829):
            raise RuntimeError("Core Q4 broker helper selected an unexpected endpoint")
        if self._stream is not None:
            return self._stream.connection(host, port, timeout)
        attempt = getattr(self._metadata_timing_local, "attempt", None)
        if attempt is not None:
            attempt.factory_count += 1
            if attempt.factory_ns is None:
                attempt.factory_ns = time.monotonic_ns()
        return http.client.HTTPConnection(host, port, timeout=timeout)

    @contextmanager
    def metadata_timing_scope(self):
        """Observe existing calls on this thread; never add or authorize a call.

        Nested scopes retain inclusive aggregates. Other threads and generation
        streams are excluded. Complete phase sums have their own denominator;
        missing factory/response observations are not zero-duration phases.
        """
        local = self._metadata_timing_local
        previous = getattr(local, "scopes", ())
        scope = _MetadataTimingScope()
        local.scopes = (*previous, scope)
        try:
            yield scope
        finally:
            scope.finish()
            local.scopes = previous

    def _path(self, config, url, method, *, generation=False):
        self.validate_config(config)
        parsed = urlsplit(url)
        allowed = {"/v1/chat/completions"} if generation else METADATA.get(method, set())
        if (parsed.scheme != "http" or parsed.netloc != "10.8.0.7:14829"
                or parsed.query or parsed.fragment or parsed.path not in allowed):
            from swaag.model import ModelBackendSlotAdmissionError
            raise ModelBackendSlotAdmissionError("Core Q4 requested an unsupported service route")
        if current_transport() is not self:
            from swaag.model import ModelBackendSlotAdmissionError
            raise ModelBackendSlotAdmissionError("Core Q4 booking scope is inactive")
        return parsed.path

    def request(self, config, method, url, *, json=None, timeout=30, **kwargs):
        path = self._path(config, url, method)
        if set(kwargs) - {"headers"}:
            raise ValueError("Unsupported core Q4 metadata request options")
        if method == "GET" and json is not None:
            raise ValueError("Unexpected booked GET body")
        body = None if json is None else self._encode(json)
        seconds = max(1, min(120, math.ceil(max(timeout) if isinstance(timeout, tuple) else timeout)))
        local = self._metadata_timing_local
        scopes = getattr(local, "scopes", ())
        lock_started = time.monotonic_ns() if scopes else None
        with self._lock:
            lock_acquired = time.monotonic_ns() if scopes else None
            # Initial route validation precedes lock acquisition. An exited
            # scope must not reach the helper while waiting for that lock.
            if current_transport() is not self:
                from swaag.model import ModelBackendSlotAdmissionError
                raise ModelBackendSlotAdmissionError("Core Q4 booking scope is inactive")
            if self._stream is not None:
                raise RuntimeError("Metadata request during active booked generation")
            from swaag.model import ModelQ4MetadataError
            started = time.monotonic()
            attempt = None
            previous_attempt = getattr(local, "attempt", None)
            if scopes:
                stamp = time.monotonic_ns()
                attempt = _MetadataAttempt(stamp, lock_acquired - lock_started)
                local.attempt = attempt
            # Only the idempotent read-only context preflight may retry a
            # transient control observation. Never replay POST /apply-template
            # or any parent-managed bundle operation with an uncertain result.
            retryable_control_read = (
                self.managed_bundle is None and method == "GET" and path == "/props"
            )
            metadata_control_retries = 2 if retryable_control_read else 0
            retry_index = 0
            while True:
                attempt = None
                if scopes:
                    stamp = time.monotonic_ns()
                    attempt = _MetadataAttempt(stamp, lock_acquired - lock_started)
                    local.attempt = attempt
                try:
                    with self.booking.response(path, body, method=method, timeout=seconds) as response:
                        if attempt is not None:
                            attempt.response_ns = time.monotonic_ns()
                        raw = response.read(MAX_METADATA_BYTES + 1)
                        if len(raw) > MAX_METADATA_BYTES:
                            raise ModelQ4MetadataError(method=method, path=path,
                                                       reason_code="metadata_response_too_large")
                        buffered = _Buffered(raw, response.status, method, path)
                    if attempt is not None:
                        attempt.completed = True
                    return buffered
                except ModelQ4MetadataError as exc:
                    if (retryable_control_read
                            and exc.reason_code == "control_unverified"
                            and retry_index < metadata_control_retries):
                        retry_index += 1
                        continue
                    raise
                except Exception as exc:
                    failure = _metadata_failure(
                        exc, method, path, elapsed_seconds=round(time.monotonic() - started, 6),
                    )
                    if (retryable_control_read
                            and failure.reason_code == "control_unverified"
                            and retry_index < metadata_control_retries):
                        retry_index += 1
                        continue
                    raise failure from None
                finally:
                    if attempt is not None:
                        end = time.monotonic_ns()
                        local.attempt = previous_attempt
                        for scope in scopes:
                            scope.record(method, path, attempt, end)

    @staticmethod
    def _encode(value):
        return json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")

    @staticmethod
    def validate_context_properties(props):
        from swaag.model import ModelQ4MetadataError
        def fail(reason):
            return ModelQ4MetadataError(method="GET", path="/props", reason_code=reason)
        if not isinstance(props, dict):
            raise fail("metadata_non_object")
        if props.get("model_alias") != ALIAS:
            raise fail("metadata_model_alias_unverified")
        generation = props.get("default_generation_settings")
        cap = generation.get("n_ctx") if isinstance(generation, dict) else None
        if type(cap) is not int or cap <= 0:
            raise fail("metadata_context_capacity_invalid")
        return cap

    def context_limit(self, config):
        # Context capacity is part of the verified live booking for this
        # transport. Fetch it once per booking; subsequent model decisions in
        # the same admitted task reuse that verified value instead of making a
        # new broker-authorized /props request. This prevents a transient
        # control-plane verification failure from interrupting an otherwise
        # valid multi-step task after tool receipts have already been produced.
        with self._lock:
            if self._verified_context_limit is not None:
                return self._verified_context_limit
            props = self.request(config, "GET", BASE + "/props").json()
            self._verified_context_limit = self.validate_context_properties(props)
            return self._verified_context_limit

    def stream(self, config, url, payload, *, timeout, cancel_check=None):
        path = self._path(config, url, "POST", generation=True)
        if payload.get("model") != ALIAS:
            from swaag.model import ModelBackendSlotAdmissionError
            raise ModelBackendSlotAdmissionError("Core Q4 wire model differs from booking")
        return _Stream(self, path, self._encode(payload),
                       max(1, min(600, math.ceil(timeout))), cancel_check)

    def _start(self, stream):
        with self._lock:
            if current_transport() is not self or self._stream is not None:
                from swaag.model import ModelBackendSlotAdmissionError
                raise ModelBackendSlotAdmissionError("Core Q4 booking stream not available")
            self._stream = stream

    def _finish(self, stream):
        with self._lock:
            if self._stream is stream:
                self._stream = None


# This is a fixed observation vocabulary, not a way to turn an exception into
# permission to dispatch again. In particular, a draining booking is not
# terminal and a missing booking ID is not proof that the request was refused.
_TERMINAL_BOOKING_STATES = frozenset({"denied", "released", "expired", "cancelled"})
_BOOKING_STATES = _TERMINAL_BOOKING_STATES | {
    "queued", "scheduled", "preparing", "active", "draining", "suspended",
}
_ADMISSION_FAILURE_CODES = _METADATA_CONTROL_CODES | {
    "booking_not_granted", "booking_wait_elapsed", "booking_request_uncertain",
    "booking_recovery_unverified", "booking_context_not_reusable",
    "unsupported_control_host", "invalid_booking_deadline",
}
_PREFLIGHT_FAILURE_CODES = _METADATA_CONTROL_CODES | {
    "metadata_unverified", "metadata_response_too_large", "metadata_invalid_json",
    "metadata_invalid_encoding", "metadata_status_unverified", "metadata_non_object",
    "metadata_model_alias_unverified", "metadata_context_capacity_invalid",
    "service_http_refused", "service_response_unverified", "transport_name_resolution",
    "transport_timeout", "transport_connection_refused", "transport_unreachable",
    "transport_connection_interrupted", "transport_protocol_unverified",
}


def _cli_failure(phase, exc):
    from swaag.model import ModelBackendSlotAdmissionError, ModelQ4MetadataError
    reason = {
        "configuration": "configuration_unverified",
        "admission": "booking_unverified",
        "metadata": "metadata_unverified",
        "command": "command_effect_unverified",
        "release": "booking_release_unverified",
    }[phase]
    if isinstance(exc, KeyboardInterrupt):
        return {"phase": phase, "reason_code": "interrupted"}
    if phase == "configuration" and isinstance(exc, ModelBackendSlotAdmissionError):
        reason = "configuration_refused"
    if phase == "admission" and len(exc.args) == 1 and type(exc.args[0]) is str:
        if exc.args[0] in _ADMISSION_FAILURE_CODES:
            reason = exc.args[0]
    failure = {"phase": phase, "reason_code": reason}
    if phase == "metadata" and isinstance(exc, ModelQ4MetadataError):
        # Preserve only the fixed, sanitized metadata failure vocabulary.
        # Never expose response bodies, credentials, command text, or helper diagnostics.
        if isinstance(exc.reason_code, str) and exc.reason_code in _PREFLIGHT_FAILURE_CODES:
            failure["reason_code"] = exc.reason_code
        if (isinstance(exc.method, str) and isinstance(exc.path, str)
                and (exc.method, exc.path) in {("GET", "/props"), ("POST", "/apply-template")}):
            failure.update(method=exc.method, path=exc.path)
            if failure["reason_code"] == "control_unverified" and exc.control_observation is not None:
                failure["control_observation"] = asdict(exc.control_observation)
            status = exc.http_status
            if type(status) is int and 100 <= status <= 599 and not 200 <= status < 300:
                failure["http_status"] = status
    return failure


def _cli_exception_exit(exc):
    if isinstance(exc, KeyboardInterrupt):
        return 130
    if isinstance(exc, SystemExit) and type(exc.code) is int and 1 <= exc.code <= 255:
        return exc.code
    return 1


def _extract_managed_bundle_args(args):
    """Remove the nonsecret identity of an already admitted parent bundle.

    The broker credential is still fetched internally from the installed
    helper. Supplying these identifiers never requests, renews, or releases a
    booking; ManagedBundleBinding verifies the exact live parent generation.
    """
    import argparse
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--managed-bundle-booking-id")
    parser.add_argument("--managed-bundle-request-key")
    parser.add_argument("--managed-bundle-generation", type=int)
    parsed, remaining = parser.parse_known_args(list(args))
    values = (parsed.managed_bundle_booking_id,
              parsed.managed_bundle_request_key,
              parsed.managed_bundle_generation)
    if not any(value is not None for value in values):
        return None, remaining
    if not all(value is not None for value in values):
        raise SystemExit(
            "A parent-owned Q4 bundle requires booking id, request key, and generation"
        )
    try:
        binding = ManagedBundleBinding(*values)
    except (TypeError, ValueError):
        raise SystemExit("The parent-owned Q4 bundle identity is invalid") from None
    return binding, remaining


def _parent_bundle_retained(observation):
    return (
        isinstance(observation, dict)
        and observation.get("booking_lifecycle") == "parent_owned_managed_bundle"
        and observation.get("local_detached") is True
        and observation.get("state") == "active"
        and observation.get("release_state") is None
        and isinstance(observation.get("booking_id"), str)
        and re.fullmatch(r"bk_[a-f0-9]{32}", observation["booking_id"]) is not None
        and type(observation.get("generation")) is int
        and observation["generation"] > 0
    )


def _cli_completion_is_verified(observation):
    return (
        isinstance(observation, dict)
        and observation.get("lease_terminal_observed") is True
    ) or _parent_bundle_retained(observation)


def main(argv=None):
    """Bounded foreground entrypoint; no implicit persistent daemon."""
    from swaag import cli
    from swaag.config import load_config
    managed_bundle, args = _extract_managed_bundle_args(
        list(sys.argv[1:] if argv is None else argv)
    )
    parsed = cli._build_parser().parse_args(args)
    if parsed.command not in {"ask", "chat", "doctor", "budget-demo"}:
        raise SystemExit("Use the core Q4 entrypoint only for bounded foreground inference")
    with resources.as_file(resources.files("swaag").joinpath("assets/core-q4.toml")) as profile:
        args = ["--config", str(profile), *args]
        resolved = cli._build_parser().parse_args(args)
        # Keep a known nonsecret identity even if admission's response is lost.
        transport = (
            CoreQ4Transport(managed_bundle=managed_bundle)
            if managed_bundle is not None
            else CoreQ4Transport(request_key="swaag-core-cli-" + secrets.token_hex(16))
        )
        phase = "configuration"
        command_invoked = False
        command_exit = None
        failure = cleanup_failure = None
        result = 1
        try:
            config = load_config(resolved.config)
            transport.validate_config(config)
            phase = "admission"
            with transport:
                try:
                    phase = "metadata"
                    capacity = transport.context_limit(config)
                    print(json.dumps({**transport.evidence(), "live_context_limit": capacity}), file=sys.stderr)
                    phase = "command"
                    command_invoked = True
                    returned = cli.main(args)
                    if type(returned) is not int or not 0 <= returned <= 255:
                        raise RuntimeError("Unexpected CLI exit result")
                    command_exit = result = returned
                except (Exception, KeyboardInterrupt, SystemExit) as exc:
                    # Preserve the primary observation before the release path;
                    # a cleanup failure must not mask a preflight/task failure.
                    failure = _cli_failure(phase, exc)
                    result = _cli_exception_exit(exc)
                finally:
                    phase = "release"
        except (Exception, KeyboardInterrupt, SystemExit) as exc:
            if phase == "release":
                cleanup_failure = _cli_failure(phase, exc)
                if isinstance(exc, KeyboardInterrupt) and result == 0:
                    result = 130
            else:
                failure = _cli_failure(phase, exc)
                result = _cli_exception_exit(exc)

        observation = transport.cli_booking_observation()
        if result == 0 and not _cli_completion_is_verified(observation):
            observation = transport.reconcile_terminal_release()
        if result == 0 and not _cli_completion_is_verified(observation):
            # The task may already have succeeded. A nonterminal/uncertain
            # locally owned lease must not become a successful overall exit.
            # A verified parent-owned bundle is different: its parent retains
            # the active lease and performs the eventual release.
            result = 3
        receipt = {
            **observation,
            "parent_lease_retained": _parent_bundle_retained(observation),
            "event": "core_q4_cli_finished", "receipt_version": 1,
            "command": parsed.command, "command_invoked": command_invoked,
            "command_exit_code": command_exit, "failure": failure,
            "cleanup_failure": cleanup_failure, "exit_code": result,
            "automatic_replay_allowed": False,
        }
        print(json.dumps(receipt), file=sys.stderr)
        return result


if __name__ == "__main__":
    # Ensure the process-global scope is the same module imported by clients.
    from swaag.core_q4 import main as run
    raise SystemExit(run())
