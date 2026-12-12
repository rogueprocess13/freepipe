"""Optional helpers for running a freepipe pipeline as an OpenClaw command-job.

Tiny on purpose. The core does not import this module.
"""
from __future__ import annotations

import os
import sys
from typing import Callable, Optional, Union

from ..config import Config
from ..errors import FreepipeError
from .._util import install_signal_handlers

DEFAULT_KEY_FILE = "~/.config/openrouter/key"
NO_REPLY = "NO_REPLY"


def config_with_key_file(path: str = DEFAULT_KEY_FILE, **overrides) -> Config:
    """Config that reads the key from `path` (never prints it)."""
    return Config.from_env(key_file=os.path.expanduser(path), **overrides)


def run_command_job(main: Callable[[], Optional[str]], *, quiet_when_empty: bool = True) -> int:
    """Run `main()` as a command-job body and print exactly one stdout line.

    `main` returns the summary line, or None / "" / "NO_REPLY" to stay silent
    (prints NO_REPLY so the scheduler does not announce anything). Errors print
    one `ERROR: ...` line and return exit code 1. SIGTERM stops cleanly.
    """
    install_signal_handlers()
    try:
        out: Union[str, None] = main()
    except KeyboardInterrupt:
        print("INTERRUPTED: progress saved, will resume")
        return 130
    except FreepipeError as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}"[:300].replace("\n", " "))
        return 1
    except Exception as exc:  # noqa: BLE001 - last-resort one-line report
        print(f"ERROR: {type(exc).__name__}: {str(exc)[:200]}".replace("\n", " "))
        return 1
    if not out or out.strip() == NO_REPLY:
        print(NO_REPLY if quiet_when_empty else "")
    else:
        print(" ".join(out.split()))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(run_command_job(lambda: NO_REPLY))
