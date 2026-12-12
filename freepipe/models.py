"""Live free-model list, capability filtering, and persisted model health."""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from ._util import atomic_write_json, file_lock, read_json
from .config import Config
from .errors import MODEL_FAULT, ErrorClass

log = logging.getLogger("freepipe.models")

#: Default preference order, from a small benchmark (Dec 2026, synthetic JSON
#: classification, long output, final-JSON-after-tool, ~6k context). Free models
#: churn: this list is a starting point, always overridable via `prefer=`.
DEFAULT_PREFER: List[str] = [
    "nvidia/nemotron-3-ultra-550b-a55b:free",   # best overall; short reasoning
    "meta/muse-ember-1.1:free",                 # fast; weaker on long tool args
    "nvidia/nemotron-3.5-lightning:free",       # needs reasoning effort "none"
    "nvidia/nemotron-3.5-super-vl:free",        # fine for short JSON
]
#: Never auto-picked: random router (not pinnable), and a model that was 100% upstream 429.
DEFAULT_AVOID: List[str] = ["openrouter/free", "google/gemma-4-26b-a4b-it:free"]


@dataclass
class ModelInfo:
    id: str
    context_length: int = 0
    supported_parameters: List[str] = field(default_factory=list)
    max_completion_tokens: Optional[int] = None
    name: str = ""

    def supports(self, capability: str) -> bool:
        cap = capability.lower()
        params = set(self.supported_parameters)
        if cap in ("structured_outputs", "json_schema"):
            return "structured_outputs" in params
        if cap in ("response_format", "json"):
            return "response_format" in params or "structured_outputs" in params
        return cap in params

    @classmethod
    def from_api(cls, raw: Dict[str, Any]) -> "ModelInfo":
        top = raw.get("top_provider") or {}
        return cls(id=raw.get("id", ""), context_length=int(raw.get("context_length") or 0),
                   supported_parameters=list(raw.get("supported_parameters") or []),
                   max_completion_tokens=top.get("max_completion_tokens"), name=raw.get("name", ""))


def is_free(raw: Dict[str, Any]) -> bool:
    """True if the model's prompt and completion prices are both zero."""
    pricing = raw.get("pricing") or {}
    try:
        return float(pricing.get("prompt", 1)) == 0 and float(pricing.get("completion", 1)) == 0
    except (TypeError, ValueError):
        return False


class HealthTracker:
    """Persisted per-model health: decayed success score and quarantine.

    Hard failures (see errors.MODEL_FAULT) count; `quarantine_after` in a row
    quarantines the model for `quarantine_secs`. MODEL_GONE quarantines at once
    for `gone_quarantine_secs`. Any success clears the streak.
    """

    def __init__(self, path: Optional[str] = None, *, quarantine_after: int = 3,
                 quarantine_secs: float = 1800.0, gone_secs: float = 86400.0,
                 decay: float = 0.9, clock: Callable[[], float] = time.time):
        self.path = os.path.expanduser(path or "~/.cache/freepipe/health.json")
        self.quarantine_after = quarantine_after
        self.quarantine_secs = quarantine_secs
        self.gone_secs = gone_secs
        self.decay = decay
        self._clock = clock

    @classmethod
    def from_config(cls, cfg: Config) -> "HealthTracker":
        return cls(cfg.state_file("health.json"), quarantine_after=cfg.quarantine_after,
                   quarantine_secs=cfg.quarantine_secs, gone_secs=cfg.gone_quarantine_secs)

    def record(self, model: str, error: Optional[ErrorClass]) -> None:
        """Record one outcome (error=None for success)."""
        if not model:
            return
        counts = error is None or error in MODEL_FAULT
        if not counts:
            return
        with file_lock(self.path + ".lock"):
            data = read_json(self.path, {}) or {}
            m = data.setdefault(model, {"score": 1.0, "streak": 0, "quarantined_until": 0.0,
                                        "last_error": None})
            now = self._clock()
            m["score"] = round(m["score"] * self.decay + (1.0 if error is None else 0.0) * (1 - self.decay), 4)
            if error is None:
                m["streak"] = 0
            else:
                m["streak"] += 1
                m["last_error"] = error.value
                if error == ErrorClass.MODEL_GONE:
                    m["quarantined_until"] = now + self.gone_secs
                elif m["streak"] >= self.quarantine_after:
                    m["quarantined_until"] = now + self.quarantine_secs
                    m["streak"] = 0
                    log.warning("model %s quarantined for %.0fs after repeated %s",
                                model, self.quarantine_secs, error.value)
            atomic_write_json(self.path, data)

    def is_quarantined(self, model: str) -> bool:
        data = read_json(self.path, {}) or {}
        return float(data.get(model, {}).get("quarantined_until", 0)) > self._clock()

    def status(self) -> Dict[str, Dict[str, Any]]:
        data = read_json(self.path, {}) or {}
        now = self._clock()
        return {k: dict(v, quarantined=float(v.get("quarantined_until", 0)) > now) for k, v in data.items()}

    def clear(self, model: Optional[str] = None) -> None:
        with file_lock(self.path + ".lock"):
            data = read_json(self.path, {}) or {}
            if model:
                data.pop(model, None)
            else:
                data = {}
            atomic_write_json(self.path, data)


class ModelCatalog:
    """Cached list of live free models plus candidate selection."""

    def __init__(self, config: Optional[Config] = None, client=None, health: Optional[HealthTracker] = None):
        self.config = config or Config.from_env()
        self._client = client
        self.health = health if health is not None else HealthTracker.from_config(self.config)
        self.cache_path = self.config.state_file("models.json")

    @property
    def client(self):
        if self._client is None:
            from .client import Client
            self._client = Client(self.config, throttle=False, budget=False, health=False)
        return self._client

    def list(self, refresh: bool = False) -> List[ModelInfo]:
        """Live free models. Uses the cache while younger than `models_ttl`;
        on fetch failure falls back to a stale cache, else returns []."""
        cached = read_json(self.cache_path, None)
        fresh = cached and time.time() - cached.get("fetched_at", 0) < self.config.models_ttl
        if cached and fresh and not refresh:
            return [ModelInfo(**m) for m in cached["models"]]
        try:
            raw = self.client.list_models()
        except (OSError, ValueError) as exc:
            log.warning("model list fetch failed (%s); using %s", exc, "stale cache" if cached else "nothing")
            return [ModelInfo(**m) for m in cached["models"]] if cached else []
        models = [ModelInfo.from_api(m) for m in raw if is_free(m) and m.get("id")]
        atomic_write_json(self.cache_path, {"fetched_at": time.time(),
                                            "models": [m.__dict__ for m in models]})
        return models

    def candidates(self, capabilities: Sequence[str] = (), min_context: int = 0,
                   prefer: Optional[Iterable[str]] = None, avoid: Iterable[str] = (),
                   include_quarantined: bool = False) -> List[str]:
        """Ordered model ids: preferred (if live and capable) first, then other
        live free models by context size. Quarantined and avoided ids are dropped.
        If the live list is unavailable, the preference list is returned unchecked."""
        prefer = list(DEFAULT_PREFER if prefer is None else prefer)
        skip = set(DEFAULT_AVOID) | set(avoid)
        live = self.list()

        def usable(mid: str) -> bool:
            return mid not in skip and (include_quarantined or not self.health.is_quarantined(mid))

        if not live:
            return [m for m in prefer if usable(m)]
        by_id = {m.id: m for m in live}

        def capable(m: ModelInfo) -> bool:
            return m.context_length >= min_context and all(m.supports(c) for c in capabilities)

        ordered = [m for m in prefer if m in by_id and capable(by_id[m]) and usable(m)]
        rest = sorted((m for m in live if m.id not in ordered and capable(m) and usable(m.id)),
                      key=lambda m: -m.context_length)
        return ordered + [m.id for m in rest]

    def pick(self, capabilities: Sequence[str] = ("tools",), min_context: int = 0,
             prefer: Optional[Iterable[str]] = None, avoid: Iterable[str] = ()) -> Optional[str]:
        """Best single model id, or None if nothing qualifies."""
        found = self.candidates(capabilities, min_context, prefer, avoid)
        return found[0] if found else None
