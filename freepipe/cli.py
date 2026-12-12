"""Command line: python -m freepipe {status,models,bench,call,selftest}."""
from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
import time
from typing import List, Optional

from .client import Client
from .config import Config
from .errors import FreepipeError, StepFailed
from .ladder import Ladder
from .models import DEFAULT_PREFER, HealthTracker, ModelCatalog


def _config(args) -> Config:
    overrides = {}
    if getattr(args, "key_file", None):
        overrides["key_file"] = args.key_file
    if getattr(args, "state_dir", None):
        overrides["state_dir"] = args.state_dir
    return Config.from_env(**overrides)


def cmd_status(args) -> int:
    cfg = _config(args)
    client = Client(cfg)
    try:
        info = client.sync_budget()
        free = info.get("free_model_daily_requests")
        print("key: ok" + (f", free tier account" if info.get("is_free_tier") else ", paid account"))
        print(f"free requests today (server): {free}")
        print(f"credit limit remaining: {info.get('limit_remaining')}")
    except (FreepipeError, OSError, ValueError) as exc:
        print(f"key info unavailable: {exc}")
    print(f"local budget: {client.budget.snapshot()}")
    print(f"throttle: next slot in {client.throttle.next_free_in():.1f}s "
          f"(rpm={cfg.rpm}, spacing={cfg.spacing:.1f}s)")
    status = HealthTracker.from_config(cfg).status()
    bad = {m: s for m, s in status.items() if s.get("quarantined")}
    print("quarantined models: " + (", ".join(f"{m} ({s.get('last_error')})" for m, s in bad.items()) or "none"))
    return 0


def cmd_models(args) -> int:
    cfg = _config(args)
    catalog = ModelCatalog(cfg)
    models = catalog.list(refresh=args.refresh)
    if not models:
        print("no models (fetch failed and no cache)")
        return 1
    print(f"{'model':52} {'ctx':>8} {'maxout':>7} caps")
    for m in sorted(models, key=lambda m: m.id):
        caps = ",".join(c for c in ("tools", "reasoning", "response_format", "structured_outputs")
                        if c in m.supported_parameters)
        mark = "*" if m.id in DEFAULT_PREFER else " "
        print(f"{mark}{m.id:51} {m.context_length:>8} {str(m.max_completion_tokens or '-'):>7} {caps}")
    print("(* = in the built-in preference list)")
    return 0


def cmd_bench(args) -> int:
    from . import bench
    argv = ["--models", args.models, "--tasks", args.tasks, "--per-cell", str(args.per_cell),
            "--budget", str(args.budget), "--effort", args.effort]
    if args.key_file:
        argv += ["--key-file", args.key_file]
    return bench.main(argv)


def cmd_call(args) -> int:
    cfg = _config(args)
    prompt = sys.stdin.read() if args.prompt == "-" else args.prompt
    ladder = Ladder(Client(cfg), args.model or None, config=cfg)
    kwargs = {"system": args.system, "max_tokens": args.max_tokens, "step": "cli"}
    if args.default is not None:
        kwargs["default"] = json.loads(args.default) if args.json else args.default
    try:
        if args.json:
            schema = json.load(open(args.schema)) if args.schema else None
            res = ladder.call_json(prompt, schema=schema, **kwargs)
            print(json.dumps(res.value, ensure_ascii=False))
        else:
            res = ladder.call_text(prompt, **kwargs)
            print(res.value)
    except StepFailed as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 2
    if args.verbose:
        for a in res.attempts:
            print(f"attempt {a.n}: {a.model} {a.error_class or 'ok'} {a.latency:.1f}s", file=sys.stderr)
    return 3 if res.used_default else 0


def cmd_selftest(args) -> int:
    """Offline end-to-end check against an in-process fake server."""
    from . import testing
    from .checkpoint import Pipeline
    from .validate import validate

    with tempfile.TemporaryDirectory() as tmp, testing.MockServer() as srv:
        cfg = Config(api_key="selftest-not-a-real-key", base_url=srv.base_url, state_dir=tmp + "/state",
                     backoff=(0.0, 0.0), rpm=600, min_spacing=0.0, daily_keep=0)
        client = Client(cfg)
        srv.queue(testing.rate_limit(), testing.ok('```json\n{"score": 3}\n```'))
        ladder = Ladder(client, ["mock/a:free"], config=cfg)
        res = ladder.call_json("x", schema={"type": "object", "required": ["score"]})
        assert res.value == {"score": 3} and len(res.attempts) == 2, res
        validate({"a": [1]}, {"type": "object", "properties": {"a": {"type": "array", "items": {"type": "integer"}}}})
        run = Pipeline("selftest", tmp + "/runs")
        run.attach(ladder)
        out = run.unit("k", lambda: 41 + 1)
        assert out == 42 and run.unit("k", lambda: 0) == 42
    print("selftest ok")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="freepipe", description="OpenRouter free-model pipeline toolkit")
    ap.add_argument("-v", "--verbose", action="store_true")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--key-file", help="file containing the API key (else $OPENROUTER_API_KEY)")
    common.add_argument("--state-dir", help="override state dir (default ~/.cache/freepipe)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", parents=[common], help="key tier, budgets, quarantined models").set_defaults(fn=cmd_status)
    p = sub.add_parser("models", parents=[common], help="live free models and capabilities")
    p.add_argument("--refresh", action="store_true")
    p.set_defaults(fn=cmd_models)
    p = sub.add_parser("bench", parents=[common], help="small synthetic benchmark")
    p.add_argument("--models", default=",".join(DEFAULT_PREFER[:3]))
    p.add_argument("--tasks", default="cls,final")
    p.add_argument("--per-cell", type=int, default=2)
    p.add_argument("--budget", type=int, default=20)
    p.add_argument("--effort", default="low")
    p.set_defaults(fn=cmd_bench)
    p = sub.add_parser("call", parents=[common], help="one-shot prompt through the ladder")
    p.add_argument("prompt", help="prompt text, or - for stdin")
    p.add_argument("--json", action="store_true", help="expect JSON; print it compactly")
    p.add_argument("--schema", help="JSON schema file (with --json)")
    p.add_argument("--model", action="append", help="repeat for fallbacks, in order")
    p.add_argument("--system")
    p.add_argument("--max-tokens", type=int)
    p.add_argument("--default", help="value to print if every attempt fails (JSON with --json)")
    p.set_defaults(fn=cmd_call)
    sub.add_parser("selftest", help="offline self-check").set_defaults(fn=cmd_selftest)
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    try:
        return args.fn(args)
    except FreepipeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
