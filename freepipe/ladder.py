"""The retry ladder: one unit of work, many chances, deterministic ending."""
from __future__ import annotations

import logging
import random
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

from . import _util
from .client import Client, Result
from .config import Config
from .errors import (FATAL, RETRYABLE, SWITCH_MODEL, BudgetExhausted, DeadlineExceeded,
                     ErrorClass as E, FatalError, StepFailed)
from .models import DEFAULT_PREFER
from .validate import ValidationError, extract_json, validate

log = logging.getLogger("freepipe.ladder")

_MISSING = object()
#: Retries on the same model before moving on, for classes where waiting rarely helps.
_SAME_MODEL_RETRIES = {E.UPSTREAM_429: 1}
_MAX_RETRY_AFTER = 600.0


@dataclass
class Attempt:
    """One model call inside a step, as logged."""

    n: int
    model: str
    error_class: Optional[str]      # ErrorClass value, "validation", or None for success
    message: str = ""
    latency: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    max_tokens: int = 0
    reasoning_effort: Optional[str] = None
    step: str = ""
    ts: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class StepResult:
    """What a ladder step produced. `used_default` is True if every attempt failed."""

    value: Any
    text: str = ""
    model: str = ""
    used_default: bool = False
    attempts: List[Attempt] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.used_default


Messages = Union[str, List[Dict[str, Any]]]


class Ladder:
    """Runs a prompt through primary model -> same-model retries -> fallback models.

    Per model: retryable failures sleep `backoff` (with jitter, honouring
    Retry-After) and retry the same model; a validation failure retries once
    with the error appended to the prompt. Empty/truncated replies double
    max_tokens (up to the cap) and switch reasoning effort to "none". Tools are
    never sent. After the last model the default is returned, or StepFailed
    raised. Fatal errors (auth, billing, daily budget) always raise.
    """

    def __init__(self, client: Optional[Client] = None, models: Optional[Sequence[str]] = None, *,
                 config: Optional[Config] = None, deadline: Optional[float] = None,
                 on_attempt: Optional[Callable[[Attempt], None]] = None,
                 sleep: Optional[Callable[[float], None]] = None,
                 rng: Optional[random.Random] = None):
        self.config = config or (client.config if client else Config.from_env())
        self.client = client or Client(self.config)
        self.models = list(models) if models else list(DEFAULT_PREFER)
        self.deadline = deadline
        self.on_attempt = on_attempt
        self._sleep = sleep
        self._rng = rng or random.Random()

    # -- deadline / sleeping -------------------------------------------------
    def set_deadline(self, seconds_from_now: Optional[float]) -> None:
        self.deadline = None if seconds_from_now is None else time.time() + seconds_from_now

    def _pause(self, seconds: float) -> None:
        if self._sleep is not None:
            if self.deadline is not None and time.time() + seconds > self.deadline:
                raise DeadlineExceeded("backoff would pass the deadline")
            self._sleep(seconds)
        else:
            _util.sleep(seconds, self.deadline)

    def _check_deadline(self) -> None:
        if self.deadline is not None and time.time() >= self.deadline:
            raise DeadlineExceeded("deadline reached")

    def _backoff_for(self, i: int, res: Result) -> float:
        base = self.config.backoff[min(i, len(self.config.backoff) - 1)] if self.config.backoff else 0.0
        jit = 1 + self._rng.uniform(-self.config.jitter, self.config.jitter)
        wait = base * jit
        if res.retry_after:
            wait = max(wait, min(res.retry_after, _MAX_RETRY_AFTER))
        return wait

    # -- public API -----------------------------------------------------------
    def call_json(self, prompt: Messages, *, schema: Optional[dict] = None,
                  validator: Optional[Callable[[Any], Any]] = None, default: Any = _MISSING,
                  system: Optional[str] = None, models: Optional[Sequence[str]] = None,
                  max_tokens: Optional[int] = None, reasoning_effort: Any = "config",
                  timeout: Optional[float] = None, temperature: Optional[float] = None,
                  response_format: Optional[dict] = None, step: str = "") -> StepResult:
        """Get a JSON value validated by `schema` and/or `validator`.

        `validator(value)` may raise ValidationError/ValueError (message is fed
        back to the model) or return a replacement value if it returns non-None.
        """
        def parse(text: str) -> Any:
            value = extract_json(text)
            if schema is not None:
                validate(value, schema)
            if validator is not None:
                try:
                    out = validator(value)
                except ValidationError:
                    raise
                except ValueError as exc:
                    raise ValidationError(str(exc), "") from None
                if out is not None:
                    value = out
            return value
        return self._run(prompt, parse, default, system, models, max_tokens, reasoning_effort,
                         timeout, temperature, response_format, step)

    def call_text(self, prompt: Messages, *, validator: Optional[Callable[[str], Any]] = None,
                  default: Any = _MISSING, system: Optional[str] = None,
                  models: Optional[Sequence[str]] = None, max_tokens: Optional[int] = None,
                  reasoning_effort: Any = "config", timeout: Optional[float] = None,
                  temperature: Optional[float] = None, step: str = "") -> StepResult:
        """Like call_json but the value is the reply text (optionally validated)."""
        def parse(text: str) -> Any:
            if validator is None:
                return text.strip()
            try:
                out = validator(text)
            except ValidationError:
                raise
            except ValueError as exc:
                raise ValidationError(str(exc), "") from None
            return text.strip() if out is None else out
        return self._run(prompt, parse, default, system, models, max_tokens, reasoning_effort,
                         timeout, temperature, None, step)

    # -- engine -------------------------------------------------------------------
    def _run(self, prompt, parse, default, system, models, max_tokens, effort, timeout,
             temperature, response_format, step) -> StepResult:
        cfg = self.config
        base_msgs = _to_messages(prompt, system)
        order = self._model_order(models)
        out = StepResult(value=None, attempts=[])
        tokens = max_tokens or cfg.max_tokens
        effort = cfg.reasoning_effort if effort == "config" else effort
        n = 0
        last = "no attempt made"
        for model in order:
            retry_i, val_retried, msgs = 0, False, base_msgs
            while n < cfg.max_attempts:
                self._check_deadline()
                n += 1
                res = self.client.chat(msgs, model, max_tokens=tokens, reasoning_effort=effort,
                                       timeout=timeout, temperature=temperature,
                                       response_format=response_format)
                error: Optional[str] = res.error.value if res.error else None
                message = res.error_message
                value = None
                if res.ok:
                    try:
                        value = parse(res.text)
                    except ValidationError as exc:
                        error, message = "validation", str(exc)
                self._record(out, n, res, error, message, tokens, effort, step)
                if error is None:
                    out.value, out.text, out.model = value, res.text, res.model
                    return out
                last = f"{model}: {error} {message}".strip()
                if res.error in FATAL:
                    cls = BudgetExhausted if res.error == E.DAILY_LIMIT else FatalError
                    raise cls(f"{res.error.value}: {message}", res.error)
                if error == "validation":
                    if val_retried:
                        break
                    val_retried = True
                    msgs = _with_feedback(base_msgs, message)
                    continue
                if res.error in SWITCH_MODEL:
                    break
                if res.error in (E.EMPTY, E.TRUNCATED):
                    tokens, effort = min(tokens * 2, cfg.max_tokens_cap), "none"
                limit = _SAME_MODEL_RETRIES.get(res.error, len(cfg.backoff))
                if res.error in RETRYABLE and retry_i < limit and n < cfg.max_attempts:
                    self._pause(self._backoff_for(retry_i, res))
                    retry_i += 1
                    continue
                break
            if n >= cfg.max_attempts:
                break
        return self._finish(out, default, last)

    def _finish(self, out: StepResult, default: Any, last: str) -> StepResult:
        if default is _MISSING:
            raise StepFailed(f"all attempts failed ({len(out.attempts)}); last: {last}", out.attempts)
        out.value, out.used_default = default, True
        return out

    def _model_order(self, models: Optional[Sequence[str]]) -> List[str]:
        order = list(models) if models else list(self.models)
        health = self.client.health
        if health is not None:
            healthy = [m for m in order if not health.is_quarantined(m)]
            if healthy:
                return healthy
        return order

    def _record(self, out: StepResult, n: int, res: Result, error: Optional[str], message: str,
                tokens: int, effort: Optional[str], step: str) -> None:
        att = Attempt(n=n, model=res.requested_model, error_class=error, message=message[:300],
                      latency=round(res.latency, 3), prompt_tokens=res.prompt_tokens,
                      completion_tokens=res.completion_tokens, reasoning_tokens=res.reasoning_tokens,
                      max_tokens=tokens, reasoning_effort=effort, step=step)
        out.attempts.append(att)
        if self.on_attempt is not None:
            self.on_attempt(att)


def _to_messages(prompt: Messages, system: Optional[str]) -> List[Dict[str, Any]]:
    msgs = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else [dict(m) for m in prompt]
    if system:
        msgs = [{"role": "system", "content": system}] + msgs
    return msgs


def _with_feedback(msgs: List[Dict[str, Any]], error: str) -> List[Dict[str, Any]]:
    """Copy of `msgs` with the validation error appended to the last user message."""
    out = [dict(m) for m in msgs]
    note = (f"\n\nYour previous reply was rejected: {error}\n"
            "Reply again with ONLY the corrected JSON, no prose and no code fences.")
    for m in reversed(out):
        if m.get("role") == "user" and isinstance(m.get("content"), str):
            m["content"] += note
            return out
    out.append({"role": "user", "content": note.strip()})
    return out


def call_json(prompt: Messages, *, models: Optional[Sequence[str]] = None,
              config: Optional[Config] = None, **kwargs) -> StepResult:
    """One-shot convenience: build a Client + Ladder from env config and run call_json."""
    ladder = Ladder(models=models, config=config)
    return ladder.call_json(prompt, **kwargs)
