#!/usr/bin/env python3
"""Worked example: score a list of items in batches, with checkpointing and the ladder.

    export OPENROUTER_API_KEY=...            # or --key-file path
    python examples/classify_posts.py --run-id demo
    python examples/classify_posts.py --run-id demo          # rerun: resumes, redoes nothing
    python examples/classify_posts.py --mock                 # no network: uses a fake server

Each batch of items is one checkpointed unit. A unit is one prompt; the ladder retries,
repairs invalid JSON once, and falls back to other models. If every attempt fails the unit
gets a deterministic default (score 0, "unscored") so the pipeline still finishes.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from freepipe import Client, Config, Ladder, Pipeline, StepFailed, testing  # noqa: E402
from freepipe.bench import synthetic_post  # noqa: E402

BATCH = 4
ITEMS = [{"id": i, "text": synthetic_post(i)} for i in range(10)]

SCHEMA = {"type": "array", "items": {
    "type": "object", "additionalProperties": False, "required": ["id", "score", "reason"],
    "properties": {"id": {"type": "integer"}, "score": {"type": "integer", "minimum": 1, "maximum": 5},
                   "reason": {"type": "string", "maxLength": 200}}}}

SYSTEM = ('You score social posts for relevance to software/cloud/AI work. Reply with ONLY a JSON array '
          'with one object per post: {"id": <post id>, "score": 1-5, "reason": "<short>"}.')


def make_prompt(batch):
    return "Posts:\n" + "\n".join(f"[{p['id']}] {p['text']}" for p in batch)


def check_batch(batch):
    """Validator: the reply must cover exactly the ids we sent (feeds an error back if not)."""
    def validator(value):
        got, want = sorted(v["id"] for v in value), sorted(p["id"] for p in batch)
        if got != want:
            raise ValueError(f"expected one entry for each id {want}, got ids {got}")
    return validator


def score_batch(ladder, batch):
    default = [{"id": p["id"], "score": 0, "reason": "unscored"} for p in batch]
    res = ladder.call_json(make_prompt(batch), system=SYSTEM, schema=SCHEMA, validator=check_batch(batch),
                           default=default, max_tokens=2048, step=f"batch-{batch[0]['id']}")
    return res.value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="classify-demo")
    ap.add_argument("--root", default="runs")
    ap.add_argument("--key-file")
    ap.add_argument("--max-runtime", type=float, default=600, help="seconds; stop cleanly, resume later")
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    server = None
    if args.mock:
        server = testing.MockServer().__enter__()
        cfg = Config(api_key="mock", base_url=server.base_url, state_dir=args.root + "/_state",
                     rpm=600, min_spacing=0, daily_keep=0)
        server.router = lambda body, n: testing.ok(_mock_for(body))
    else:
        cfg = Config.from_env(**({"key_file": args.key_file} if args.key_file else {}))

    batches = [ITEMS[i:i + BATCH] for i in range(0, len(ITEMS), BATCH)]
    ladder = Ladder(Client(cfg), config=cfg)
    with Pipeline(args.run_id, args.root) as run:       # lock: cron overlap raises RunLocked
        run.attach(ladder)                              # every attempt goes to events.jsonl
        try:
            summary = run.map(batches, lambda b: score_batch(ladder, b),
                              key=lambda b: f"batch-{b[0]['id']}", max_runtime=args.max_runtime)
        except StepFailed as exc:  # not raised here (default given); shown for completeness
            print("failed:", exc)
            return 1
        scores = [row for batch in batches if run.is_done(f"batch-{batch[0]['id']}")
                  for row in run.get(f"batch-{batch[0]['id']}")]
        run.once("final-report", lambda: print(f"final report: scored {len(scores)} items"))
        print(run.summary_line())
        print("stopped early:" if summary.stopped else "complete:", summary.stopped or summary.complete)
    if server:
        server.__exit__(None, None, None)
    return 0


def _mock_for(body):
    import re
    ids = [int(x) for x in re.findall(r"^\[(\d+)\]", body["messages"][-1]["content"], re.M)]
    return "[" + ",".join(f'{{"id": {i}, "score": 3, "reason": "mock"}}' for i in ids) + "]"


if __name__ == "__main__":
    sys.exit(main())
