"""Checkpointed pipeline runs: resumable, crash-safe, one result file per unit."""
from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional

from ._util import atomic_write_json, atomic_write_text, file_lock, read_json
from .errors import BudgetExhausted, DeadlineExceeded, FatalError, FreepipeError, StepFailed
from .validate import ValidationError, validate

log = logging.getLogger("freepipe.checkpoint")

PENDING, OK, FAILED, SKIPPED = "pending", "ok", "failed", "skipped"


class RunLocked(FreepipeError):
    """Another process is already running this run directory."""


@dataclass
class MapSummary:
    """What a `Pipeline.map` call did. `stopped` is None when all units were processed."""

    total: int = 0
    ok: int = 0            # units finished OK (including ones already done before this call)
    failed: int = 0
    skipped: int = 0
    pending: int = 0
    processed_now: int = 0
    stopped: Optional[str] = None  # "max_runtime", "batch_limit", "budget", "deadline", "fatal"

    @property
    def complete(self) -> bool:
        return self.pending == 0 and self.failed == 0


def _safe_name(key: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", key)[:60].strip("._") or "unit"
    return f"{stem}-{hashlib.sha1(key.encode()).hexdigest()[:10]}"


def default_key(item: Any) -> str:
    """Stable key for an item: strings as-is, otherwise a hash of canonical JSON."""
    if isinstance(item, str):
        return item
    return hashlib.sha1(json.dumps(item, sort_keys=True, default=str).encode()).hexdigest()[:16]


class Pipeline:
    """A run directory `<root>/<run_id>/` holding state, unit results, markers, events.

    Layout: state.json, units/<key>.json, markers/<name>.done, events.jsonl, run.lock.
    All writes are atomic; every unit result is its own file, so a crash can lose
    at most the unit in flight.
    """

    def __init__(self, run_id: str, root: str = "runs", *, validate_result: Any = None):
        self.run_id = run_id
        self.dir = os.path.join(os.path.expanduser(root), run_id)
        self.units_dir = os.path.join(self.dir, "units")
        self.markers_dir = os.path.join(self.dir, "markers")
        self.state_path = os.path.join(self.dir, "state.json")
        self.events_path = os.path.join(self.dir, "events.jsonl")
        self.validate_result = validate_result  # schema dict or callable(value)
        for d in (self.units_dir, self.markers_dir):
            os.makedirs(d, exist_ok=True)
        self.state: Dict[str, Any] = read_json(self.state_path, None) or {
            "run_id": run_id, "created": time.time(), "units": {}, "meta": {}}
        self._lock_cm: Optional[contextlib.AbstractContextManager] = None

    # -- locking ---------------------------------------------------------------
    def __enter__(self) -> "Pipeline":
        cm = file_lock(os.path.join(self.dir, "run.lock"), blocking=False)
        if not cm.__enter__():
            cm.__exit__(None, None, None)
            raise RunLocked(f"run {self.run_id} is locked by another process")
        self._lock_cm = cm
        return self

    def __exit__(self, *exc) -> None:
        if self._lock_cm is not None:
            self._lock_cm.__exit__(*exc)
            self._lock_cm = None

    # -- events -------------------------------------------------------------------
    def event(self, kind: str, **data: Any) -> None:
        """Append one JSON line to events.jsonl (single O_APPEND write)."""
        line = json.dumps({"ts": time.time(), "kind": kind, **data}, default=str) + "\n"
        fd = os.open(self.events_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, line.encode())
        finally:
            os.close(fd)

    def record_attempt(self, attempt) -> None:
        """Ladder `on_attempt` hook: log each model call as a "call" event."""
        self.event("call", **attempt.to_dict())

    def attach(self, ladder) -> None:
        """Make `ladder` log every attempt into this run's event log."""
        ladder.on_attempt = self.record_attempt

    def events(self) -> Iterator[Dict[str, Any]]:
        try:
            with open(self.events_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    try:
                        yield json.loads(line)
                    except ValueError:
                        continue  # torn final line after a crash
        except OSError:
            return

    # -- unit bookkeeping ------------------------------------------------------------
    def _unit_path(self, key: str) -> str:
        return os.path.join(self.units_dir, _safe_name(key) + ".json")

    def _set_status(self, key: str, status: str, **extra: Any) -> None:
        u = self.state["units"].setdefault(key, {"attempts": 0})
        u.update(status=status, updated=time.time(), **extra)
        atomic_write_json(self.state_path, self.state)

    def _valid(self, value: Any, validate_result: Any) -> bool:
        check = validate_result if validate_result is not None else self.validate_result
        if check is None:
            return True
        try:
            if isinstance(check, dict):
                validate(value, check)
            else:
                check(value)
        except (ValidationError, ValueError):
            return False
        return True

    def get(self, key: str, validate_result: Any = None) -> Any:
        """Stored value for `key`, or raise KeyError if missing/corrupt/invalid."""
        doc = read_json(self._unit_path(key), None)
        if not isinstance(doc, dict) or doc.get("status") != OK or doc.get("key") != key \
                or not self._valid(doc.get("value"), validate_result):
            raise KeyError(key)
        return doc["value"]

    def is_done(self, key: str, validate_result: Any = None) -> bool:
        try:
            self.get(key, validate_result)
            return True
        except KeyError:
            return False

    def status(self, key: str) -> str:
        if self.is_done(key):
            return OK
        st = self.state["units"].get(key, {}).get("status", PENDING)
        return PENDING if st == OK else st  # "ok" in state but file missing/invalid -> redo

    def put(self, key: str, value: Any) -> None:
        """Atomically store a unit result and mark it ok."""
        atomic_write_json(self._unit_path(key), {"key": key, "status": OK, "value": value,
                                                 "ts": time.time()})
        self._set_status(key, OK, error=None)

    def skip(self, key: str, reason: str = "") -> None:
        self._set_status(key, SKIPPED, reason=reason)
        self.event("skip", key=key, reason=reason)

    def results(self) -> Dict[str, Any]:
        """All valid unit results by key."""
        return {k: self.get(k) for k in list(self.state["units"]) if self.is_done(k)}

    def unit(self, key: str, fn: Callable[..., Any], *args: Any, validate_result: Any = None,
             **kwargs: Any) -> Any:
        """Memoised unit of work: return the stored result if valid, else run
        `fn(*args, **kwargs)`, store, and return it. Exceptions mark the unit failed
        and propagate (KeyboardInterrupt leaves it pending)."""
        try:
            return self.get(key, validate_result)
        except KeyError:
            pass
        u = self.state["units"].setdefault(key, {"attempts": 0})
        u["attempts"] += 1
        t0 = time.time()
        try:
            value = fn(*args, **kwargs)
        except (KeyboardInterrupt, SystemExit):
            self._set_status(key, PENDING, error="interrupted")
            raise
        except (BudgetExhausted, DeadlineExceeded, FatalError):
            self._set_status(key, PENDING, error="stopped")
            raise
        except Exception as exc:
            self._set_status(key, FAILED, error=f"{type(exc).__name__}: {str(exc)[:300]}")
            self.event("unit_failed", key=key, error=type(exc).__name__, seconds=round(time.time() - t0, 3))
            raise
        if not self._valid(value, validate_result):
            self._set_status(key, FAILED, error="result failed validation")
            raise ValidationError("unit result failed validation", key)
        self.put(key, value)
        self.event("unit_ok", key=key, seconds=round(time.time() - t0, 3))
        return value

    # -- batch processing ----------------------------------------------------------------
    def map(self, units: Iterable[Any], fn: Callable[[Any], Any], *, key: Callable[[Any], str] = default_key,
            batch_size: Optional[int] = None, max_runtime: Optional[float] = None,
            retry_failed: bool = True, validate_result: Any = None) -> MapSummary:
        """Process `units` serially with `fn(item)`, persisting after every unit.

        Already-done units are skipped. Stops cleanly (progress saved, resumable) when
        `max_runtime` seconds have elapsed, after `batch_size` units were processed in
        this call, or on a budget/deadline/fatal error. A unit raising StepFailed or any
        other Exception is recorded as failed and the loop continues; failed units are
        retried on the next call if `retry_failed`.
        """
        items = list(units)
        summary = MapSummary(total=len(items))
        start = time.monotonic()
        self.event("map_start", total=len(items), batch_size=batch_size, max_runtime=max_runtime)
        for item in items:
            k = key(item)
            st = self.status(k)
            if st in (OK, SKIPPED) or (st == FAILED and not retry_failed):
                continue
            if batch_size is not None and summary.processed_now >= batch_size:
                summary.stopped = "batch_limit"
                break
            if max_runtime is not None and time.monotonic() - start >= max_runtime:
                summary.stopped = "max_runtime"
                break
            summary.processed_now += 1
            try:
                self.unit(k, fn, item, validate_result=validate_result)
            except BudgetExhausted:
                summary.stopped = "budget"
                break
            except DeadlineExceeded:
                summary.stopped = "deadline"
                break
            except FatalError:
                summary.stopped = "fatal"
                self._finalise(items, key, summary)
                self.event("map_end", **summary.__dict__)
                raise
            except (StepFailed, ValidationError):
                continue
            except Exception:
                log.exception("unit %s failed", k)
                continue
        self._finalise(items, key, summary)
        self.event("map_end", **{k: v for k, v in summary.__dict__.items()})
        return summary

    def _finalise(self, items: List[Any], key: Callable[[Any], str], summary: MapSummary) -> None:
        counts = Counter(self.status(key(i)) for i in items)
        summary.ok, summary.failed = counts[OK], counts[FAILED]
        summary.skipped, summary.pending = counts[SKIPPED], counts[PENDING]

    # -- once-only side effects ----------------------------------------------------------
    def _marker(self, name: str) -> str:
        return os.path.join(self.markers_dir, _safe_name(name) + ".done")

    def marker_done(self, name: str) -> bool:
        return os.path.exists(self._marker(name))

    def mark_done(self, name: str, payload: Any = None) -> None:
        atomic_write_json(self._marker(name), {"name": name, "ts": time.time(), "payload": payload})

    def done_marker(self, name: str) -> Optional[Dict[str, Any]]:
        """Marker contents if set, else None."""
        return read_json(self._marker(name), None)

    def once(self, name: str, fn: Callable[[], Any], *, if_interrupted: str = "retry") -> Any:
        """Run `fn()` at most once per run (e.g. a final Slack post).

        Writes `<name>.started` before and `.done` after. If a previous process died between
        them the outcome is ambiguous: `if_interrupted="retry"` (at-least-once) runs again,
        `"skip"` (at-most-once) does not. Returns fn's result, or None if skipped.
        """
        if self.marker_done(name):
            return None
        started = self._marker(name) + ".started"
        if os.path.exists(started) and if_interrupted == "skip":
            self.event("once_skipped_ambiguous", name=name)
            return None
        atomic_write_text(started, str(time.time()))
        result = fn()
        self.mark_done(name)
        with contextlib.suppress(OSError):
            os.unlink(started)
        self.event("once_done", name=name)
        return result

    # -- reporting -----------------------------------------------------------------------
    def summary(self) -> Dict[str, Any]:
        """Aggregate stats from state and the event log."""
        calls, failures = 0, Counter()
        tokens = Counter()
        per_model: Dict[str, Counter] = defaultdict(Counter)
        for ev in self.events():
            if ev.get("kind") != "call":
                continue
            calls += 1
            m = per_model[ev.get("model", "?")]
            m["calls"] += 1
            if ev.get("error_class"):
                failures[ev["error_class"]] += 1
            else:
                m["ok"] += 1
            for f in ("prompt_tokens", "completion_tokens", "reasoning_tokens"):
                tokens[f] += int(ev.get(f) or 0)
        units = Counter(self.status(k) for k in self.state["units"])
        return {"run_id": self.run_id, "units": dict(units), "calls": calls,
                "tokens": dict(tokens), "failures_by_class": dict(failures),
                "per_model": {k: {"calls": v["calls"], "ok": v["ok"],
                                  "success_rate": round(v["ok"] / v["calls"], 3) if v["calls"] else None}
                              for k, v in per_model.items()}}

    def summary_line(self) -> str:
        s = self.summary()
        u = s["units"]
        fails = sum(s["failures_by_class"].values())
        return (f"run {self.run_id}: ok={u.get('ok', 0)} failed={u.get('failed', 0)} "
                f"pending={u.get('pending', 0)} calls={s['calls']} call_failures={fails} "
                f"tokens={sum(s['tokens'].values())}")
