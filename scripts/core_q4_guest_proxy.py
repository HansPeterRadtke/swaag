#!/usr/bin/env python3
"""Bounded guest-facing proxy for the enrolled SWAAG-core Q4 transport.

The proxy owns one normal CoreQ4Transport scope.  Guests receive no broker
credential and can reach only the fixed Q4 metadata/generation routes.
"""
from __future__ import annotations
import argparse, http.server, json, time, threading
from importlib import resources
from urllib.parse import urlsplit
from swaag.config import load_config
from swaag.model import ModelQ4MetadataError
from swaag.core_q4 import BASE, CoreQ4Transport

_ALLOWED_GET = frozenset({"/v1/models", "/props", "/health", "/v1/health"})
_ALLOWED_POST = frozenset({"/tokenize", "/apply-template", "/v1/tokenize", "/v1/apply-template", "/v1/chat/completions"})
_BACKEND_PATH = {"/v1/tokenize": "/tokenize", "/v1/apply-template": "/apply-template"}
_MAX_BODY = 16 * 1024 * 1024
_METADATA_CACHE_TTL = 30.0

def metadata(server, method, path, body):
    """Retry one transient read through the same admission and deadline."""
    deadline = time.monotonic() + server.metadata_timeout
    try:
        return server.transport.request(server.config, method, BASE + path,
                                        json=body, timeout=server.metadata_timeout)
    except ModelQ4MetadataError as exc:
        transient = exc.reason_code in {
            "transport_connection_interrupted", "transport_timeout",
            "transport_connection_refused", "transport_unreachable",
            "service_response_unverified", "control_unverified",
        } or (exc.reason_code == "service_http_refused" and exc.http_status in (502, 503, 504))
        if (method != "GET" or path not in _ALLOWED_GET or body is not None
                or not transient or deadline - time.monotonic() < 2):
            raise
        time.sleep(0.5)
        remaining = int(deadline - time.monotonic())
        if remaining < 1:
            raise
        return server.transport.request(server.config, method, BASE + path,
                                        json=None, timeout=remaining)


class Handler(http.server.BaseHTTPRequestHandler):
    server_version = "SWAAGCoreQ4GuestProxy/1"
    def log_message(self, fmt, *args):
        return
    def do_GET(self): self._relay("GET")
    def do_POST(self): self._relay("POST")
    def _relay(self, method):
        path = urlsplit(self.path).path
        if self.path != path or path not in (_ALLOWED_GET if method == "GET" else _ALLOWED_POST):
            self.send_error(403); return
        n = int(self.headers.get("Content-Length", "0") or "0")
        if n < 0 or n > _MAX_BODY:
            self.send_error(413); return
        raw = self.rfile.read(n) if n else b""
        try:
            body = json.loads(raw) if raw else None
        except (UnicodeDecodeError, json.JSONDecodeError):
            self.send_error(400); return
        try:
            if path == "/v1/chat/completions":
                if not isinstance(body, dict): raise ValueError("JSON object required")
                if body.get("model") != "qwen38-q4-default":
                    raise ValueError("Unrecognized booked model")
                stream = self.server.transport.stream(
                    self.server.config, BASE + path, body,
                    timeout=self.server.generation_timeout)
                stream.open()
                try:
                    stream.raise_for_status()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for line in stream.iter_lines():
                        self.wfile.write(line)
                        self.wfile.write(b"\n")
                        self.wfile.flush()
                finally:
                    stream.close()
                return
            else:
                backend_path = _BACKEND_PATH.get(path, path)
                cached = (self.server.get_cached_metadata(backend_path)
                          if method == "GET" and body is None and hasattr(self.server, "get_cached_metadata")
                          else None)
                if cached is not None:
                    data = cached
                else:
                    response = metadata(self.server, method, backend_path, body)
                    response.raise_for_status()
                    data = response.text.encode("utf-8")
                    if (method == "GET" and body is None
                            and hasattr(self.server, "set_cached_metadata")):
                        self.server.set_cached_metadata(backend_path, data)
                    response.close()
                    response = None
        except Exception:
            self.send_error(502); return
        finally:
            if 'response' in locals() and response is not None: response.close()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers(); self.wfile.write(data)

def serve(host, port, request_key, duration_seconds, metadata_timeout, generation_timeout):
    with resources.as_file(resources.files("swaag").joinpath("assets/core-q4.toml")) as profile:
        config = load_config([profile])
    with CoreQ4Transport(request_key=request_key, duration_seconds=duration_seconds) as transport:
        server = http.server.ThreadingHTTPServer((host, port), Handler)
        server.transport, server.config = transport, config
        server.metadata_timeout, server.generation_timeout = metadata_timeout, generation_timeout
        server.metadata_cache_ttl = _METADATA_CACHE_TTL
        server.metadata_cache = {}
        server.metadata_cache_lock = threading.Lock()
        def get_cached_metadata(path):
            now = time.monotonic()
            with server.metadata_cache_lock:
                item = server.metadata_cache.get(path)
                if item is None:
                    return None
                at, data = item
                if now - at > server.metadata_cache_ttl:
                    server.metadata_cache.pop(path, None)
                    return None
                return data
        def set_cached_metadata(path, data):
            with server.metadata_cache_lock:
                server.metadata_cache[path] = (time.monotonic(), data)
        server.get_cached_metadata = get_cached_metadata
        server.set_cached_metadata = set_cached_metadata
        try: server.serve_forever()
        finally: server.server_close()

def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--request-key", required=True)
    p.add_argument("--duration-seconds", type=int, default=1800)
    p.add_argument("--metadata-timeout", type=int, default=30)
    p.add_argument("--generation-timeout", type=int, default=600)
    a=p.parse_args(argv)
    if not (1 <= a.port <= 65535): p.error("invalid port")
    serve(a.host,a.port,a.request_key,a.duration_seconds,a.metadata_timeout,a.generation_timeout)
if __name__ == "__main__": main()
