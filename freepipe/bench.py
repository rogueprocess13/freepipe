"""Small, budget-capped reliability benchmark for free models (synthetic tasks only).

    python -m freepipe.bench --models a:free,b:free --budget 40 [--tasks cls,list,final]

Each cell is one single-attempt call (no ladder) so failure classes are visible.
Requests go through the shared throttle and daily budget.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections import Counter, defaultdict
from typing import Any, Callable, Dict, List, Optional, Tuple

from .client import Client, Result
from .config import Config
from .errors import BudgetExhausted
from .models import DEFAULT_PREFER
from .validate import ValidationError, extract_json, validate

TOPICS = ["hiring", "cloud migration", "product launch", "personal milestone", "AI tooling", "conference recap"]


def synthetic_post(i: int) -> str:
    """Deterministic fake social post number `i`."""
    rnd = random.Random(i)
    return (f"Excited to share that our team of {rnd.randint(3, 40)} just wrapped a {rnd.choice(TOPICS)} "
            f"project at ExampleCorp #{i}. Lesson: {rnd.choice(['start small', 'measure first', 'automate the boring bits'])}. "
            "#synthetic")


CLS_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["relevant", "topic", "score"],
              "properties": {"relevant": {"type": "boolean"}, "topic": {"type": "string", "minLength": 1},
                             "score": {"type": "integer", "minimum": 1, "maximum": 5}}}
LIST_SCHEMA = {"type": "array", "minItems": 12, "maxItems": 12,
               "items": {"type": "object", "required": ["id", "title"],
                         "properties": {"id": {"type": "integer"}, "title": {"type": "string"}}}}
FINAL_SCHEMA = {"type": "object", "required": ["count", "summary"],
                "properties": {"count": {"type": "integer", "const": 3}, "summary": {"type": "string", "minLength": 1}}}


def _task_cls(i: int) -> Tuple[List[dict], dict, int]:
    sys_p = ('Classify the post. Reply with ONLY a JSON object {"relevant": bool, "topic": string, '
             '"score": integer 1-5}. relevant=true if it is about software, AI or cloud work.')
    return [{"role": "system", "content": sys_p}, {"role": "user", "content": synthetic_post(i)}], CLS_SCHEMA, 4096


def _task_list(i: int) -> Tuple[List[dict], dict, int]:
    prompt = ('Write a JSON array of exactly 12 objects, each {"id": integer 1..12, "title": a 10-word '
              f'made-up headline about topic number {i}}}. Reply with ONLY the JSON array.')
    return [{"role": "user", "content": prompt}], LIST_SCHEMA, 8192


def _task_final(i: int) -> Tuple[List[dict], dict, int]:
    msgs = [{"role": "user", "content": "Count the files in /data and answer with JSON {\"count\": n, \"summary\": str}."},
            {"role": "assistant", "content": "I ran ls on /data."},
            {"role": "user", "content": "Tool output: a.txt\nb.txt\nc.txt\nNow produce the final JSON only."}]
    return msgs, FINAL_SCHEMA, 4096


TASKS: Dict[str, Callable[[int], Tuple[List[dict], dict, int]]] = {"cls": _task_cls, "list": _task_list, "final": _task_final}


def judge(res: Result, schema: dict) -> str:
    """'ok' or a short failure label (error class or validation)."""
    if res.error:
        return res.error.value
    try:
        validate(extract_json(res.text), schema)
    except ValidationError:
        return "validation"
    return "ok"


def run_bench(client: Client, models: List[str], tasks: List[str], per_cell: int, budget: int,
              effort: Optional[str] = "low", out=sys.stdout) -> Dict[str, Any]:
    """Run the grid, never exceeding `budget` requests. Returns raw per-cell stats."""
    cells: Dict[Tuple[str, str], Dict[str, Any]] = defaultdict(lambda: {"n": 0, "ok": 0, "lat": [], "fail": Counter()})
    sent = 0
    try:
        for i in range(per_cell):
            for task in tasks:
                for model in models:
                    if sent >= budget:
                        raise StopIteration
                    msgs, schema, max_tokens = TASKS[task](i)
                    res = client.chat(msgs, model, max_tokens=max_tokens, reasoning_effort=effort)
                    sent += 1
                    verdict = judge(res, schema)
                    c = cells[(model, task)]
                    c["n"] += 1
                    if verdict == "ok":
                        c["ok"] += 1
                        c["lat"].append(res.latency)
                    else:
                        c["fail"][verdict] += 1
    except (StopIteration, BudgetExhausted):
        pass
    print_table(cells, out)
    print(f"requests sent: {sent} (budget {budget})", file=out)
    return {"sent": sent, "cells": {f"{m}|{t}": {"n": c["n"], "ok": c["ok"], "fail": dict(c["fail"]),
                                                  "median_latency": statistics.median(c["lat"]) if c["lat"] else None}
                                    for (m, t), c in cells.items()}}


def print_table(cells: Dict[Tuple[str, str], Dict[str, Any]], out=sys.stdout) -> None:
    print(f"{'model':46} {'task':6} {'ok/n':7} {'median_s':9} failures", file=out)
    for (model, task), c in sorted(cells.items()):
        med = f"{statistics.median(c['lat']):.1f}" if c["lat"] else "-"
        fails = ",".join(f"{k}:{v}" for k, v in c["fail"].items()) or "-"
        print(f"{model:46} {task:6} {c['ok']}/{c['n']:<5} {med:9} {fails}", file=out)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="freepipe.bench", description=__doc__)
    ap.add_argument("--models", default=",".join(DEFAULT_PREFER[:3]), help="comma-separated model ids")
    ap.add_argument("--tasks", default="cls,final", help=f"comma-separated from {sorted(TASKS)}")
    ap.add_argument("--per-cell", type=int, default=2)
    ap.add_argument("--budget", type=int, default=20, help="hard cap on requests sent")
    ap.add_argument("--effort", default="low", help="reasoning effort: none, low, or omit")
    ap.add_argument("--key-file")
    ap.add_argument("--json-out", help="write raw stats to this file")
    args = ap.parse_args(argv)
    cfg = Config.from_env(key_file=args.key_file) if args.key_file else Config.from_env()
    client = Client(cfg)
    effort = None if args.effort == "omit" else args.effort
    stats = run_bench(client, [m for m in args.models.split(",") if m], args.tasks.split(","),
                      args.per_cell, args.budget, effort)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(stats, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
