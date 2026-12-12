"""Configuration for every freepipe component, overridable via FREEPIPE_* env vars."""
from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from typing import Optional, Tuple

from .errors import FatalError

ENV_KEY = "OPENROUTER_API_KEY"


@dataclass
class Config:
    """All tunables in one place. Every field has a FREEPIPE_<NAME> env override.

    `api_key` is never printed (repr hides it). Key resolution order:
    `api_key`, then `key_file`, then the OPENROUTER_API_KEY environment variable.
    """

    base_url: str = "https://openrouter.ai/api/v1"
    api_key: Optional[str] = field(default=None, repr=False)
    key_file: Optional[str] = None
    state_dir: str = "~/.cache/freepipe"       # throttle, budget, health, model cache
    # rate limiting
    rpm: int = 12                              # free tier allows 20/min; stay well below
    min_spacing: Optional[float] = None        # seconds between requests; default 60/rpm
    daily_limit: int = 1000                    # 1000 with >= $10 lifetime credit, else 50
    daily_keep: int = 100                      # requests left for other consumers
    grace_secs: float = 30.0                   # hold back this long after an interactive marker touch (0 = off)
    grace_max: float = 300.0                   # never defer one request longer than this because of the marker
    grace_file: Optional[str] = None           # marker file; default <state_dir>/interactive.touch
    # requests
    timeout: float = 120.0                     # hard per-request timeout, seconds
    max_tokens: int = 4096
    max_tokens_cap: int = 16384
    reasoning_effort: Optional[str] = "low"    # "none" | "low" | None (omit)
    user_agent: str = "freepipe/0.1"
    # ladder
    backoff: Tuple[float, ...] = (20.0, 60.0, 180.0)
    jitter: float = 0.25                       # +/- fraction applied to each backoff
    max_attempts: int = 10                     # total attempts per unit of work
    # models
    models_ttl: float = 6 * 3600.0
    quarantine_after: int = 3                  # consecutive hard failures
    quarantine_secs: float = 1800.0
    gone_quarantine_secs: float = 24 * 3600.0

    @property
    def spacing(self) -> float:
        return self.min_spacing if self.min_spacing is not None else 60.0 / max(1, self.rpm)

    @property
    def grace_path(self) -> str:
        return os.path.expanduser(self.grace_file) if self.grace_file else self.state_file("interactive.touch")

    @property
    def state_path(self) -> str:
        return os.path.expanduser(self.state_dir)

    def state_file(self, name: str) -> str:
        return os.path.join(self.state_path, name)

    def resolve_key(self) -> str:
        """Return the API key or raise FatalError. Never logs the key."""
        if self.api_key:
            return self.api_key.strip()
        if self.key_file:
            path = os.path.expanduser(self.key_file)
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    key = fh.read().strip()
            except OSError as exc:
                raise FatalError(f"cannot read key file {path}: {exc.strerror}") from None
            if key:
                return key
            raise FatalError(f"key file {path} is empty")
        env = os.environ.get(ENV_KEY, "").strip()
        if env:
            return env
        raise FatalError(f"no API key: set {ENV_KEY} or pass key_file")

    @classmethod
    def from_env(cls, **overrides) -> "Config":
        """Build a Config from FREEPIPE_* env vars, then apply keyword overrides."""
        values = {}
        for f in dataclasses.fields(cls):
            raw = os.environ.get("FREEPIPE_" + f.name.upper())
            if raw is None or f.name == "api_key":
                continue
            values[f.name] = _coerce(f.name, raw)
        values.update(overrides)
        return cls(**values)


def _coerce(name: str, raw: str):
    if name == "backoff":
        return tuple(float(x) for x in raw.split(",") if x.strip())
    if name in ("rpm", "daily_limit", "daily_keep", "max_tokens", "max_tokens_cap",
                "max_attempts", "quarantine_after"):
        return int(raw)
    if name in ("min_spacing", "timeout", "grace_secs", "grace_max", "jitter", "models_ttl", "quarantine_secs",
                "gone_quarantine_secs"):
        return float(raw)
    if name == "reasoning_effort":
        return None if raw.lower() in ("", "omit", "null") else raw
    return raw
