"""An in-process fake OpenRouter for offline tests, demos and `freepipe selftest`.

Queue behaviours with `server.queue(...)`; each POST /chat/completions consumes
one (an exhausted queue answers with a plain OK reply). Behaviours are dicts of
`status`, `body` (JSON), `raw` (bytes), `headers`, `delay` (seconds).
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional


def completion(text: str = "ok", *, finish: str = "stop", model: str = "mock/model:free",
               tool_calls: Optional[list] = None, reasoning_tokens: int = 0,
               completion_tokens: int = 5) -> Dict[str, Any]:
    msg: Dict[str, Any] = {"role": "assistant", "content": text}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return {"id": "gen-1", "model": model,
            "choices": [{"index": 0, "finish_reason": finish, "message": msg}],
            "usage": {"prompt_tokens": 10, "completion_tokens": completion_tokens,
                      "completion_tokens_details": {"reasoning_tokens": reasoning_tokens}}}


def ok(text: str = "ok", **kw) -> dict:
    return {"status": 200, "body": completion(text, **kw)}


def rate_limit(retry_after: Optional[float] = None) -> dict:
    return {"status": 429, "headers": {"Retry-After": str(retry_after)} if retry_after is not None else {},
            "body": {"error": {"code": 429, "message": "Rate limit exceeded: free-models rate limit"}}}


def upstream_429() -> dict:
    return {"status": 429, "body": {"error": {"code": 429, "message": "temporarily rate-limited upstream",
            "metadata": {"provider_name": "ExampleProvider", "raw": "shared pool"}}}}


def daily_limit() -> dict:
    return {"status": 429, "body": {"error": {"code": 429, "message": "Rate limit exceeded: free-models-per-day"}}}


def body_error() -> dict:
    return {"status": 200, "body": {"error": {"code": 500, "message": "provider returned error"}}}


def empty_length() -> dict:
    return ok("", finish="length", reasoning_tokens=4000)


def empty_stop() -> dict:
    return ok("", finish="stop")


def truncated(text: str = '{"a": ') -> dict:
    return ok(text, finish="length")


def bad_json() -> dict:
    return {"status": 200, "raw": b"<html>not json</html>"}


def text_tool_call() -> dict:
    return ok('<tool_call><function=exec>{"command": "ls"}</function></tool_call>')


def gone() -> dict:
    return {"status": 404, "body": {"error": {"code": 404, "message": "No endpoints found for model"}}}


def neg_balance() -> dict:
    return {"status": 402, "body": {"error": {"code": 402, "message": "Insufficient credits"}}}


def unauthorized() -> dict:
    return {"status": 401, "body": {"error": {"code": 401, "message": "No auth credentials found"}}}


def server_error(status: int = 503) -> dict:
    return {"status": status, "body": {"error": {"code": status, "message": "service unavailable"}}}


def slow(seconds: float, text: str = "late") -> dict:
    return dict(ok(text), delay=seconds)


def midstream_error() -> dict:
    return ok("partial", finish="error")


class MockServer:
    """Threaded HTTP server. Use as a context manager; `base_url` ends with /api/v1."""

    def __init__(self) -> None:
        self.behaviours: List[dict] = []
        self.requests: List[Dict[str, Any]] = []
        self.router: Optional[Callable[[dict, int], Optional[dict]]] = None
        self.models: List[dict] = []
        self.key_data: Dict[str, Any] = {"free_model_daily_requests": {"used": 10, "limit": 1000, "remaining": 990}}
        self._lock = threading.Lock()
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(target=lambda: self._httpd.serve_forever(poll_interval=0.02), daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._httpd.server_address[1]}/api/v1"

    def queue(self, *behaviours: dict) -> "MockServer":
        with self._lock:
            self.behaviours.extend(behaviours)
        return self

    def __enter__(self) -> "MockServer":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()

    def _next(self, body: dict) -> dict:
        with self._lock:
            n = len(self.requests)
            self.requests.append({"body": body, "t": time.time()})
        if self.router is not None:
            chosen = self.router(body, n)
            if chosen is not None:
                return chosen
        with self._lock:
            if self.behaviours:
                return self.behaviours.pop(0)
        return ok("ok")

    def _handler(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):  # silence
                pass

            def _send(self, status: int, payload: bytes, headers: Optional[dict] = None) -> None:
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    for k, v in (headers or {}).items():
                        self.send_header(k, v)
                    self.end_headers()
                    self.wfile.write(payload)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def do_GET(self):
                if self.path.endswith("/models"):
                    self._send(200, json.dumps({"data": server.models}).encode())
                elif self.path.endswith("/key"):
                    self._send(200, json.dumps({"data": server.key_data}).encode())
                else:
                    self._send(404, b"{}")

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                try:
                    body = json.loads(self.rfile.read(length) or b"{}")
                except ValueError:
                    body = {}
                body["_auth"] = "present" if self.headers.get("Authorization") else "missing"
                beh = server._next(body)
                if beh.get("delay"):
                    time.sleep(beh["delay"])
                payload = beh.get("body", {})
                if payload.get("model") == "mock/model:free" and body.get("model"):
                    payload = dict(payload, model=body["model"])  # echo the requested model
                raw = beh["raw"] if "raw" in beh else json.dumps(payload).encode()
                self._send(beh.get("status", 200), raw, beh.get("headers"))

        return Handler
