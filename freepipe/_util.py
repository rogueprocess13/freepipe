"""Small internal helpers: atomic files, file locks, interruptible sleep, redaction."""
from __future__ import annotations

import contextlib
import json
import os
import re
import signal
import time
import uuid
from typing import Any, Iterator, Optional

from .errors import DeadlineExceeded

try:  # POSIX only; on other platforms locks degrade to no-ops.
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore


def atomic_write_text(path: str, text: str) -> None:
    """Write `text` to `path` atomically: tmp file + fsync + rename + dir fsync."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    tmp = os.path.join(directory, f".{os.path.basename(path)}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    try:
        dfd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except OSError:  # pragma: no cover - some filesystems refuse directory fsync
        pass


def atomic_write_json(path: str, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False))


def read_json(path: str, default: Any = None) -> Any:
    """Read JSON, returning `default` if the file is missing or corrupt."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


@contextlib.contextmanager
def file_lock(path: str, blocking: bool = True) -> Iterator[bool]:
    """Exclusive advisory lock on `path` (created if needed). Yields True if held.

    With blocking=False yields False instead of waiting when someone else holds it.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    held = False
    try:
        if fcntl is None:  # pragma: no cover
            held = True
        else:
            flags = fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
            try:
                fcntl.flock(fd, flags)
                held = True
            except BlockingIOError:
                held = False
        yield held
    finally:
        if held and fcntl is not None:
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


class Terminated(KeyboardInterrupt):
    """Raised in the main thread when SIGTERM arrives (after install_signal_handlers)."""


def install_signal_handlers() -> None:
    """Turn SIGTERM into `Terminated` so sleeps and loops stop promptly and cleanly."""
    def _handler(signum, frame):  # noqa: ARG001
        raise Terminated("SIGTERM received")
    signal.signal(signal.SIGTERM, _handler)


def sleep(seconds: float, deadline: Optional[float] = None, slice_s: float = 0.25) -> None:
    """Sleep in short slices so signals are handled promptly.

    Raises DeadlineExceeded (without sleeping the full time) if the wait would
    run past the absolute `deadline` (epoch seconds).
    """
    if seconds <= 0:
        return
    end = time.time() + seconds
    if deadline is not None and end > deadline:
        raise DeadlineExceeded(f"sleep of {seconds:.0f}s would pass the deadline")
    while True:
        left = end - time.time()
        if left <= 0:
            return
        time.sleep(min(slice_s, left))


_SECRET_PATTERNS = [
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{8,}"),
    re.compile(r"sk-or-[A-Za-z0-9_\-]{6,}"),
    re.compile(r"(?i)(api[_-]?key['\"]?\s*[:=]\s*['\"]?)[A-Za-z0-9._\-]{8,}"),
]


def redact(text: Any, *secrets: Optional[str]) -> str:
    """Remove known secrets and key-looking strings from `text`."""
    out = str(text)
    for secret in secrets:
        if secret and len(secret) >= 6:
            out = out.replace(secret, "[REDACTED]")
    out = _SECRET_PATTERNS[0].sub(r"\1[REDACTED]", out)
    out = _SECRET_PATTERNS[1].sub("[REDACTED]", out)
    out = _SECRET_PATTERNS[2].sub(r"\1[REDACTED]", out)
    return out
