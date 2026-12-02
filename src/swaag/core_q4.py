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
from pathlib import Path
import socket
import sys
import threading
from importlib import resources
from urllib.parse import urlsplit

PROJECT = "owner-20261128-swaag-core"
RESOURCE = "thor/resident-qwen-q4"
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


# Exact, nonsecret reason codes emitted by the installed Infra helper.
# Unknown exceptions remain unverified; never forward arbitrary exception text.
_METADATA_CONTROL_CODES = frozenset({
    "active_booking_required", "service_credential_unverified",
    "local_control_no_new_privileges", "control_unverified",
    "unsupported_service_request", "booking_binding_unverified",
    "active_booking_unverified", "booking_scope_unverified",
    "booking_result_unverified", "control_packet_too_large",
})


def _metadata_failure(exc, method, path):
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
    return ModelQ4MetadataError(method=method, path=path, reason_code=reason, http_status=status)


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

    def connection(self, host, port, timeout):
        stream = self

        class Connection(http.client.HTTPConnection):
            def connect(self):
                super().connect()
                stream._socket = self.sock
                if stream._canceled.is_set():
                    stream.shutdown()
                    self.close()
                    raise OSError("Canceled booked connection before dispatch")
        return Connection(host, port, timeout=timeout)

    def open(self):
        from swaag.model import ModelInferenceEffectUncertainError
        from swaag.preemption import ModelCallPreempted
        if self._canceled.is_set() or (self.cancel_check is not None and self.cancel_check()):
            raise ModelCallPreempted("Canceled before booked generation")
        self.owner._start(self)
        try:
            self._manager = self.owner.booking.response(
                self.path, self.body, method="POST", timeout=self.timeout)
            self.response = self._manager.__enter__()
            self.status_code = self.response.status
        except BaseException as exc:
            self._manager = None
            self.owner._finish(self)
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            if self._canceled.is_set():
                raise ModelCallPreempted("Booked generation interrupted") from None
            # The helper can refuse before sending or lose a sent response.
            # Do not infer no-send status or repeat a generation.
            raise ModelInferenceEffectUncertainError("Booked generation refused or unverified; not replayed") from None

    def raise_for_status(self):
        if not 200 <= self.status_code < 300:
            raise RuntimeError("Unexpected booked generation status")

    @property
    def text(self):
        return self.response.read(MAX_METADATA_BYTES).decode("utf-8")

    def iter_lines(self, *, decode_unicode=False):
        while True:
            line = self.response.readline(MAX_METADATA_BYTES + 1)
            if not line:
                return
            if len(line) > MAX_METADATA_BYTES:
                from swaag.model import ModelStreamProtocolError
                raise ModelStreamProtocolError("Booked stream line exceeds bound")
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


class CoreQ4Transport:
    def __init__(self, *, factory=None, request_key=None, duration_seconds=1800):
        self.factory = factory
        self.request_key = request_key
        self.duration_seconds = duration_seconds
        self.booking = None
        self._lock = threading.RLock()
        self._stream = None
        self._entered = False
        self._release_state = None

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
            self.booking = factory(PROJECT, "q4", request_key=self.request_key,
                                   duration_seconds=self.duration_seconds,
                                   connection_factory=self._connection)
            self.booking.__enter__()
            try:
                row = self.booking.row
                if (self.booking.resource != RESOURCE or self.booking.project != PROJECT
                        or row.get("state") != "active"
                        or row.get("claims") != {RESOURCE: "shared"}):
                    raise RuntimeError("Core Q4 active booking identity unverified")
                _ACTIVE = self
            except BaseException:
                self.booking.__exit__(*sys.exc_info())
                raise
        return self

    def __exit__(self, *exc):
        global _ACTIVE
        with self._lock:
            if self._stream is not None:
                raise RuntimeError("Cannot release a core booking while its response remains active")
            try:
                self.booking.__exit__(*exc)
                self._release_state = self.booking.release_state
            finally:
                with _SCOPE_LOCK:
                    if _ACTIVE is self:
                        _ACTIVE = None

    def evidence(self):
        if self.booking is None:
            raise RuntimeError("Core Q4 booking not initialized")
        row = self.booking.row
        return {"project": PROJECT, "resource": RESOURCE, "booking_id": self.booking.id,
                "generation": row.get("generation"), "state": row.get("state"),
                "release_state": self._release_state}

    def _connection(self, host, port, timeout):
        if (host, port) != ("10.8.0.7", 14829):
            raise RuntimeError("Core Q4 broker helper selected an unexpected endpoint")
        if self._stream is not None:
            return self._stream.connection(host, port, timeout)
        return http.client.HTTPConnection(host, port, timeout=timeout)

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
        with self._lock:
            if self._stream is not None:
                raise RuntimeError("Metadata request during active booked generation")
            from swaag.model import ModelQ4MetadataError
            try:
                with self.booking.response(path, body, method=method, timeout=seconds) as response:
                    raw = response.read(MAX_METADATA_BYTES + 1)
                    if len(raw) > MAX_METADATA_BYTES:
                        raise ModelQ4MetadataError(method=method, path=path,
                                                   reason_code="metadata_response_too_large")
                    return _Buffered(raw, response.status, method, path)
            except ModelQ4MetadataError:
                raise
            except Exception as exc:
                raise _metadata_failure(exc, method, path) from None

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
        props = self.request(config, "GET", BASE + "/props").json()
        return self.validate_context_properties(props)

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


def main(argv=None):
    """Bounded foreground entrypoint; no implicit persistent daemon."""
    from swaag import cli
    from swaag.config import load_config
    args = list(sys.argv[1:] if argv is None else argv)
    parsed = cli._build_parser().parse_args(args)
    if parsed.command not in {"ask", "chat", "doctor", "budget-demo"}:
        raise SystemExit("Use the core Q4 entrypoint only for bounded foreground inference")
    with resources.as_file(resources.files("swaag").joinpath("assets/core-q4.toml")) as profile:
        args = ["--config", str(profile), *args]
        resolved = cli._build_parser().parse_args(args)
        config = load_config(resolved.config)
        transport = CoreQ4Transport()
        transport.validate_config(config)
        with transport:
            # Validate the actual server before any agent task starts.
            capacity = transport.context_limit(config)
            print(json.dumps({**transport.evidence(), "live_context_limit": capacity}), file=sys.stderr)
            result = cli.main(args)
        print(json.dumps(transport.evidence()), file=sys.stderr)
        if transport.evidence()["release_state"] in (None, "unverified"):
            return 1
        return result


if __name__ == "__main__":
    # Ensure the process-global scope is the same module imported by clients.
    from swaag.core_q4 import main as run
    raise SystemExit(run())
