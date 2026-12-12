"""Cross-process rate limiting (sliding window + min spacing) and a daily budget.

State lives in small JSON files guarded by an flock, so any number of
processes (cron jobs, shell calls, workers) share one limiter.
"""
from __future__ import annotations

import datetime as _dt
import os
import time
from typing import Any, Callable, Dict, Optional

from ._util import atomic_write_json, file_lock, read_json, sleep as _isleep
from .config import Config
from .errors import BudgetExhausted


class Throttle:
    """Sliding-window limiter with minimum spacing, shared through a state file.

    At most `rpm` requests start in any `window` seconds and consecutive
    requests start at least `min_spacing` seconds apart. `penalize()` blocks
    every process for a while (used after a 429 / Retry-After).
    """

    def __init__(self, path: Optional[str] = None, rpm: int = 12,
                 min_spacing: Optional[float] = None, window: float = 60.0, *,
                 clock: Callable[[], float] = time.time,
                 sleep: Optional[Callable[[float], None]] = None,
                 grace_file: Optional[str] = None, grace_secs: float = 0.0, grace_max: float = 300.0):
        self.path = os.path.expanduser(path or "~/.cache/freepipe/throttle.json")
        # "Interactive grace": while `grace_file` was touched less than `grace_secs` ago, batch callers
        # hold back (a person is waiting on the same account). Bounded by `grace_max` per acquire so a
        # chatty marker can never starve a batch. Disabled when grace_secs <= 0 or no file is set.
        self.grace_file = os.path.expanduser(grace_file) if grace_file else None
        self.grace_secs = float(grace_secs)
        self.grace_max = float(grace_max)
        self.rpm = max(1, int(rpm))
        self.min_spacing = float(min_spacing) if min_spacing is not None else window / self.rpm
        self.window = float(window)
        self._clock = clock
        self._sleep = sleep or _isleep

    @classmethod
    def from_config(cls, cfg: Config) -> "Throttle":
        return cls(cfg.state_file("throttle.json"), cfg.rpm, cfg.spacing,
                   grace_file=cfg.grace_path, grace_secs=cfg.grace_secs, grace_max=cfg.grace_max)

    # -- state helpers -------------------------------------------------
    def _load(self) -> Dict[str, Any]:
        st = read_json(self.path, {}) or {}
        st.setdefault("stamps", [])
        st.setdefault("blocked_until", 0.0)
        return st

    def _wait_needed(self, st: Dict[str, Any], now: float) -> float:
        """Seconds until a request may start, given state `st`."""
        stamps = [t for t in st["stamps"] if now - t < self.window]
        st["stamps"] = stamps
        wait = max(0.0, float(st["blocked_until"]) - now)
        if stamps:
            wait = max(wait, stamps[-1] + self.min_spacing - now)
        if len(stamps) >= self.rpm:
            wait = max(wait, stamps[-self.rpm] + self.window - now)
        return wait

    def _grace_wait(self, now: float, waited: float) -> float:
        """Seconds to keep holding back because an interactive request was announced recently."""
        if not self.grace_file or self.grace_secs <= 0 or waited >= self.grace_max:
            return 0.0
        try:
            touched = os.stat(self.grace_file).st_mtime
        except OSError:
            return 0.0
        return max(0.0, touched + self.grace_secs - now)

    # -- public API ------------------------------------------------------
    def acquire(self, timeout: Optional[float] = None) -> float:
        """Block until a slot is free, claim it, return seconds waited.

        Raises TimeoutError if `timeout` seconds pass without a slot.
        """
        start = self._clock()
        while True:
            with file_lock(self.path + ".lock"):
                st = self._load()
                now = self._clock()
                wait = max(self._wait_needed(st, now), self._grace_wait(now, now - start))
                if wait <= 0:
                    st["stamps"].append(now)
                    atomic_write_json(self.path, st)
                    return now - start
            if timeout is not None and self._clock() - start + wait > timeout:
                raise TimeoutError("throttle: no slot within timeout")
            self._sleep(min(wait, 5.0) + 0.001)

    def next_free_in(self, waited: float = 0.0) -> float:
        """Seconds until the next request could start (does not claim a slot)."""
        with file_lock(self.path + ".lock"):
            now = self._clock()
            return max(self._wait_needed(self._load(), now), self._grace_wait(now, waited))

    def wait_until_clear(self, timeout: Optional[float] = None) -> float:
        """Wait until a slot is available without claiming it; return seconds waited."""
        start = self._clock()
        while True:
            wait = self.next_free_in(self._clock() - start)
            if wait <= 0:
                return self._clock() - start
            if timeout is not None and self._clock() - start + wait > timeout:
                raise TimeoutError("throttle: not clear within timeout")
            self._sleep(min(wait, 5.0) + 0.001)

    def penalize(self, seconds: float) -> None:
        """Block all processes for `seconds` from now (e.g. after Retry-After)."""
        with file_lock(self.path + ".lock"):
            st = self._load()
            st["blocked_until"] = max(float(st["blocked_until"]), self._clock() + seconds)
            atomic_write_json(self.path, st)


def mark_interactive(path: Optional[str] = None) -> None:
    """Announce that a person is waiting on the shared free quota: batch throttles pause for `grace_secs`.

    Touches `path` (default ~/.cache/freepipe/interactive.touch). Never raises."""
    p = os.path.expanduser(path or os.path.join(os.environ.get("FREEPIPE_STATE_DIR") or "~/.cache/freepipe",
                                                "interactive.touch"))
    p = os.path.expanduser(p)
    try:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "a"):
            os.utime(p, None)
    except OSError:
        pass


def _utc_day(ts: float) -> str:
    return _dt.datetime.fromtimestamp(ts, _dt.timezone.utc).strftime("%Y-%m-%d")


class DailyBudget:
    """Counts free-model requests per UTC day and refuses to dip below a reserve.

    The local counter is authoritative between syncs. `sync()` accepts the
    `free_model_daily_requests` object from `GET /api/v1/key`; afterwards the
    remaining count is the server value minus local requests made since.
    The server counter lags by up to ~2 minutes, so it is a floor, not a mirror.
    """

    def __init__(self, path: Optional[str] = None, limit: int = 1000, keep: int = 100, *,
                 clock: Callable[[], float] = time.time):
        self.path = os.path.expanduser(path or "~/.cache/freepipe/budget.json")
        self.limit = int(limit)
        self.keep = int(keep)
        self._clock = clock

    @classmethod
    def from_config(cls, cfg: Config) -> "DailyBudget":
        return cls(cfg.state_file("budget.json"), cfg.daily_limit, cfg.daily_keep)

    def _load(self) -> Dict[str, Any]:
        st = read_json(self.path, {}) or {}
        today = _utc_day(self._clock())
        if st.get("day") != today:
            st = {"day": today, "used": 0, "since_sync": 0, "remote": None}
        st.setdefault("since_sync", 0)
        return st

    def _remaining(self, st: Dict[str, Any]) -> int:
        local = self.limit - st["used"]
        remote = st.get("remote")
        if remote and remote.get("remaining") is not None:
            return min(local, int(remote["remaining"]) - st["since_sync"])
        return local

    def snapshot(self) -> Dict[str, Any]:
        with file_lock(self.path + ".lock"):
            st = self._load()
            return {"day": st["day"], "used_local": st["used"], "limit": self.limit,
                    "remaining": self._remaining(st), "keep": self.keep, "remote": st.get("remote")}

    def remaining(self) -> int:
        return self.snapshot()["remaining"]

    def reserve(self, n: int = 1) -> int:
        """Claim `n` requests. Raises BudgetExhausted if fewer than `keep` would remain."""
        with file_lock(self.path + ".lock"):
            st = self._load()
            left = self._remaining(st)
            if left - n < self.keep:
                raise BudgetExhausted(
                    f"daily free budget: {left} left, reserve margin {self.keep}, wanted {n}")
            st["used"] += n
            st["since_sync"] += n
            atomic_write_json(self.path, st)
            return left - n

    def refund(self, n: int = 1) -> None:
        """Give back requests that never reached a model."""
        with file_lock(self.path + ".lock"):
            st = self._load()
            st["used"] = max(0, st["used"] - n)
            st["since_sync"] = max(0, st["since_sync"] - n)
            atomic_write_json(self.path, st)

    def sync(self, info: Optional[Dict[str, Any]]) -> None:
        """Adopt the server's `free_model_daily_requests` {used, limit, remaining}."""
        if not info:
            return
        with file_lock(self.path + ".lock"):
            st = self._load()
            if info.get("limit"):
                self.limit = int(info["limit"])
            remaining = info.get("remaining")
            if remaining is None and info.get("limit") is not None and info.get("used") is not None:
                remaining = int(info["limit"]) - int(info["used"])
            st["remote"] = {"used": info.get("used"), "limit": info.get("limit"),
                            "remaining": remaining, "at": self._clock()}
            st["since_sync"] = 0
            if info.get("used") is not None:
                st["used"] = max(st["used"], int(info["used"]))
            atomic_write_json(self.path, st)
