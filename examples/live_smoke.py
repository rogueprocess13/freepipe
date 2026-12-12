#!/usr/bin/env python3
"""Live smoke test (NOT part of the unit tests). Uses at most 15 real free-model requests.

    python examples/live_smoke.py --key-file /path/to/keyfile      # or OPENROUTER_API_KEY

Classifies 4 synthetic posts through the ladder, then demonstrates checkpoint resume:
the first pass stops after 2 units (batch_size=2), the second pass completes the rest
and must not call the model again for the first two. Prints counts and failures by class.
"""
import argparse
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from freepipe import Client, Config, Ladder, Pipeline  # noqa: E402
from freepipe.bench import CLS_SCHEMA, synthetic_post  # noqa: E402

HARD_CAP = 15
MODELS = ["nvidia/nemotron-3-ultra-550b-a55b:free", "meta/muse-ember-1.1:free"]
SYSTEM = ('Classify the post. Reply with ONLY a JSON object {"relevant": bool, "topic": string, '
          '"score": integer 1-5}. relevant=true if it is about software, AI or cloud work.')


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key-file")
    args = ap.parse_args()
    workdir = tempfile.mkdtemp(prefix="freepipe-smoke-")
    # max_attempts=3 per unit x 4 units = 12 requests worst case, under HARD_CAP
    cfg = Config.from_env(state_dir=os.path.join(workdir, "state"), max_attempts=3,
                          backoff=(20.0, 60.0, 180.0), **({"key_file": args.key_file} if args.key_file else {}))
    client = Client(cfg)
    try:
        info = client.sync_budget()
        print("free requests before:", info.get("free_model_daily_requests"))
    except Exception as exc:  # noqa: BLE001
        print("could not read /key:", type(exc).__name__)
    ladder = Ladder(client, MODELS, config=cfg)
    items = [{"id": i, "text": synthetic_post(100 + i)} for i in range(4)]
    calls = []

    def classify(item):
        calls.append(item["id"])
        return ladder.call_json(item["text"], system=SYSTEM, schema=CLS_SCHEMA, step=f"item-{item['id']}",
                                default={"relevant": False, "topic": "unscored", "score": 1}).value

    with Pipeline("smoke", os.path.join(workdir, "runs")) as run:
        run.attach(ladder)
        s1 = run.map(items, classify, key=lambda it: f"item-{it['id']}", batch_size=2)
        print(f"pass 1: ok={s1.ok} pending={s1.pending} stopped={s1.stopped}")
        first_pass_calls = list(calls)
    with Pipeline("smoke", os.path.join(workdir, "runs")) as run:  # fresh process-equivalent resume
        run.attach(ladder)
        s2 = run.map(items, classify, key=lambda it: f"item-{it['id']}")
        print(f"pass 2: ok={s2.ok} pending={s2.pending} processed_now={s2.processed_now}")
        resumed_calls = calls[len(first_pass_calls):]
        assert not set(first_pass_calls) & set(resumed_calls), "resume redid finished units"
        for k, v in run.results().items():
            print(" ", k, v)
        summary = run.summary()
    n_requests = summary["calls"]
    print("model calls:", n_requests, "| tokens:", summary["tokens"])
    print("failures by class:", summary["failures_by_class"] or "none")
    print("per model:", summary["per_model"])
    print("units:", summary["units"], "| resume redid nothing: True")
    try:
        print("free requests after:", client.key_info().get("free_model_daily_requests"), "(lags ~2 min)")
    except Exception:  # noqa: BLE001
        pass
    shutil.rmtree(workdir, ignore_errors=True)
    assert n_requests <= HARD_CAP
    return 0


if __name__ == "__main__":
    sys.exit(main())
