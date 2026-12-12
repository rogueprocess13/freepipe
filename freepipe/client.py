"""Minimal OpenRouter chat-completions client that classifies every failure."""
from __future__ import annotations

import email.utils
import http.client
import json
import logging
import re
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from ._util import redact
from .config import Config
from .errors import NOT_COUNTED, BudgetExhausted, ErrorClass as E
from .throttle import DailyBudget, Throttle

log = logging.getLogger("freepipe.client")

_DEFAULT = object()
_TEXT_TOOL = re.compile(r"<tool_call>|<function=|<\|tool_call")


@dataclass
class Result:
    """Outcome of one chat call. `ok` is True when `error` is None."""

    text: str = ""
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    finish_reason: Optional[str] = None
    usage: Dict[str, Any] = field(default_factory=dict)
    reasoning_tokens: int = 0
    model: str = ""                      # model that actually answered
    requested_model: str = ""
    latency: float = 0.0
    error: Optional[E] = None
    status: Optional[int] = None         # HTTP status, None for timeouts/network
    error_message: str = ""              # redacted, safe to log
    error_info: Dict[str, Any] = field(default_factory=dict)  # provider_name, code ...
    retry_after: Optional[float] = None
    reasoning: str = ""

    @property
    def ok(self) -> bool:
        return self.error is None

    @property
    def prompt_tokens(self) -> int:
        return int(self.usage.get("prompt_tokens") or 0)

    @property
    def completion_tokens(self) -> int:
        return int(self.usage.get("completion_tokens") or 0)


def parse_retry_after(value: Optional[str]) -> Optional[float]:
    """Parse a Retry-After header (seconds or HTTP date) into seconds."""
    if not value:
        return None
    value = value.strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = email.utils.parsedate_to_datetime(value)
        return max(0.0, when.timestamp() - time.time())
    except (TypeError, ValueError):
        return None


def _error_obj(body: Any) -> Optional[dict]:
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        return body["error"]
    if isinstance(body, dict) and isinstance(body.get("error"), str):
        return {"message": body["error"]}
    return None


def classify_http_error(status: int, body: Any) -> Tuple[E, Dict[str, Any]]:
    """Map an HTTP error status (or body error code) to an ErrorClass."""
    err = _error_obj(body) or {}
    meta = err.get("metadata") or {}
    info = {"code": err.get("code"), "provider": meta.get("provider_name")}
    msg = str(err.get("message", "")).lower()
    if status == 429:
        if info["provider"] or meta.get("raw"):
            return E.UPSTREAM_429, info
        if "per-day" in msg or "per day" in msg or "daily" in msg:
            return E.DAILY_LIMIT, info
        return E.RATE_LIMIT, info
    if status == 402:
        return E.NEGATIVE_BALANCE, info
    if status in (401, 403):
        return E.AUTH, info
    if status == 404:
        return E.MODEL_GONE, info
    if status == 408:
        return E.TIMEOUT, info
    if status >= 500:
        return E.SERVER, info
    return E.BODY_ERROR, info


class Client:
    """Chat-completions client. One `chat()` call = at most one HTTP request.

    Rate limiting (Throttle), the daily budget and model health tracking are
    on by default and shared across processes through `config.state_dir`.
    Pass `throttle=False`, `budget=False` or `health=False` to disable them.
    """

    def __init__(self, config: Optional[Config] = None, *, throttle=None, budget=None, health=None):
        self.config = config or Config.from_env()
        self._key: Optional[str] = None
        self.throttle = Throttle.from_config(self.config) if throttle is None else (throttle or None)
        self.budget = DailyBudget.from_config(self.config) if budget is None else (budget or None)
        if health is None:
            from .models import HealthTracker  # local import: models imports client types
            health = HealthTracker.from_config(self.config)
        self.health = health or None

    # -- plumbing ---------------------------------------------------------
    @property
    def key(self) -> str:
        if self._key is None:
            self._key = self.config.resolve_key()
        return self._key

    def _redact(self, text: Any) -> str:
        return redact(text, self._key)[:500]

    def _request(self, method: str, path: str, body: Optional[dict], timeout: float
                 ) -> Tuple[int, Dict[str, str], bytes]:
        """Raw HTTP. Returns (status, headers, bytes) for any HTTP status.

        Raises socket.timeout for timeouts and OSError for network problems.
        The timeout bounds every socket operation and, via a deadline checked
        between reads, the total time of the response body.
        """
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(
            self.config.base_url.rstrip("/") + path, data=data, method=method,
            headers={"Authorization": "Bearer " + self.key, "Content-Type": "application/json",
                     "User-Agent": self.config.user_agent})
        deadline = time.monotonic() + timeout
        try:
            resp = urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as exc:
            return exc.code, dict(exc.headers.items()), self._read(exc, deadline)
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (socket.timeout, TimeoutError)):
                raise socket.timeout("timed out") from None
            raise OSError(self._redact(exc.reason)) from None
        with resp:
            return resp.status, dict(resp.headers.items()), self._read(resp, deadline)

    @staticmethod
    def _read(resp, deadline: float) -> bytes:
        chunks = []
        while True:
            if time.monotonic() > deadline:
                raise socket.timeout("total timeout")
            try:
                chunk = resp.read(65536)
            except http.client.IncompleteRead as exc:
                raise OSError("incomplete read") from exc
            if not chunk:
                return b"".join(chunks)
            chunks.append(chunk)

    # -- simple endpoints --------------------------------------------------
    def _get_json(self, path: str, timeout: float = 30.0) -> Any:
        status, _h, raw = self._request("GET", path, None, timeout)
        if status != 200:
            raise OSError(f"GET {path} -> HTTP {status}")
        return json.loads(raw)

    def key_info(self) -> Dict[str, Any]:
        """`GET /key` -> the `data` object (limits, usage, free_model_daily_requests)."""
        return self._get_json("/key").get("data", {})

    def sync_budget(self) -> Dict[str, Any]:
        """Fetch /key and feed free_model_daily_requests to the local budget."""
        info = self.key_info()
        if self.budget is not None:
            self.budget.sync(info.get("free_model_daily_requests"))
        return info

    def list_models(self) -> List[Dict[str, Any]]:
        """`GET /models` -> raw model objects."""
        return self._get_json("/models", 60.0).get("data", [])

    # -- chat --------------------------------------------------------------
    def chat(self, messages: List[Dict[str, Any]], model: Optional[str] = None, *,
             tools: Optional[list] = None, tool_choice: Any = None,
             response_format: Optional[dict] = None, max_tokens: Optional[int] = None,
             reasoning_effort: Any = _DEFAULT, timeout: Optional[float] = None,
             temperature: Optional[float] = None, extra: Optional[dict] = None) -> Result:
        """Send one chat completion and return a classified Result (never raises
        for model/HTTP failures; raises FatalError only if no API key exists)."""
        from .models import DEFAULT_PREFER
        cfg = self.config
        model = model or DEFAULT_PREFER[0]
        effort = cfg.reasoning_effort if reasoning_effort is _DEFAULT else reasoning_effort
        body: Dict[str, Any] = {"model": model, "messages": messages, "stream": False,
                                "max_tokens": max_tokens or cfg.max_tokens}
        if effort:
            body["reasoning"] = {"effort": effort}
        if tools:
            body["tools"] = tools
            if tool_choice is not None:
                body["tool_choice"] = tool_choice
        if response_format:
            body["response_format"] = response_format
        if temperature is not None:
            body["temperature"] = temperature
        if extra:
            body.update(extra)
        _ = self.key  # fail fast (FatalError) before consuming throttle/budget

        res = Result(requested_model=model, model=model)
        try:
            if self.budget is not None:
                self.budget.reserve(1)
        except BudgetExhausted as exc:
            res.error, res.error_message = E.DAILY_LIMIT, str(exc)
            return res
        if self.throttle is not None:
            self.throttle.acquire()

        t0 = time.monotonic()
        try:
            status, headers, raw = self._request("POST", "/chat/completions", body,
                                                 timeout or cfg.timeout)
        except (socket.timeout, TimeoutError):
            res.error, res.error_message = E.TIMEOUT, f"no complete response within {timeout or cfg.timeout:.0f}s"
        except OSError as exc:
            res.error, res.error_message = E.NETWORK, self._redact(exc)
        else:
            res.status = status
            self._interpret(res, status, headers, raw)
        res.latency = time.monotonic() - t0
        self._after(res)
        return res

    def _after(self, res: Result) -> None:
        """Refund budget, share Retry-After across processes, record model health."""
        if res.error in NOT_COUNTED and self.budget is not None:
            self.budget.refund(1)
        if res.error == E.RATE_LIMIT and self.throttle is not None:
            self.throttle.penalize(min(res.retry_after or 0.0, 300.0))
        if self.health is not None:
            self.health.record(res.requested_model, res.error)
        level = logging.INFO if res.ok else logging.WARNING
        log.log(level, "chat model=%s ok=%s error=%s status=%s latency=%.1fs",
                res.requested_model, res.ok, res.error.value if res.error else "-",
                res.status, res.latency)

    # -- response interpretation ---------------------------------------------
    def _interpret(self, res: Result, status: int, headers: Dict[str, str], raw: bytes) -> None:
        lower = {k.lower(): v for k, v in headers.items()}
        res.retry_after = parse_retry_after(lower.get("retry-after"))
        try:
            body = json.loads(raw)
        except ValueError:
            body = None
        if status != 200:
            res.error, res.error_info = classify_http_error(status, body)
            res.error_message = self._redact(
                (_error_obj(body) or {}).get("message") or raw[:200].decode("utf-8", "replace"))
            return
        if body is None or not isinstance(body, dict):
            res.error, res.error_message = E.BAD_JSON, "response body is not a JSON object"
            return
        err = _error_obj(body)
        if err is not None and not body.get("choices"):
            code = err.get("code")
            as_status = code if code in (401, 402, 403, 404, 429) else 200
            cls, res.error_info = classify_http_error(as_status, body)
            res.error = cls
            res.error_message = self._redact(err.get("message", "error object in 200 body"))
            return
        self._fill_from_choice(res, body)

    def _fill_from_choice(self, res: Result, body: dict) -> None:
        res.model = body.get("model") or res.requested_model
        res.usage = body.get("usage") or {}
        details = res.usage.get("completion_tokens_details") or {}
        res.reasoning_tokens = int(details.get("reasoning_tokens") or 0)
        choices = body.get("choices") or []
        if not choices:
            res.error, res.error_message = E.EMPTY, "no choices in response"
            return
        choice = choices[0]
        msg = choice.get("message") or {}
        res.finish_reason = choice.get("finish_reason")
        content = msg.get("content")
        if isinstance(content, list):  # some providers return content parts
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        res.text = content or ""
        res.reasoning = msg.get("reasoning") or ""
        res.tool_calls = _normalise_tool_calls(msg.get("tool_calls"))
        if res.finish_reason == "error" or choice.get("error"):
            res.error = E.BODY_ERROR
            res.error_message = self._redact((choice.get("error") or {}).get("message", "finish_reason=error"))
        elif res.finish_reason == "length":
            res.error, res.error_message = E.TRUNCATED, "finish_reason=length (max_tokens reached)"
        elif not res.text.strip() and not res.tool_calls:
            res.error, res.error_message = E.EMPTY, "empty content"
        elif not res.tool_calls and _TEXT_TOOL.search(res.text):
            res.error, res.error_message = E.TEXT_TOOL_CALL, "tool call written as plain text"


def _normalise_tool_calls(raw: Any) -> List[Dict[str, Any]]:
    out = []
    for tc in raw or []:
        fn = tc.get("function") or {}
        args = fn.get("arguments")
        parsed = None
        if isinstance(args, str):
            try:
                parsed = json.loads(args)
            except ValueError:
                parsed = None
        elif isinstance(args, dict):
            parsed, args = args, json.dumps(args)
        out.append({"id": tc.get("id"), "name": fn.get("name"), "arguments": args, "args": parsed})
    return out
