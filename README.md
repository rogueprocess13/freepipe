# freepipe

Slow, patient, checkpointed batch pipelines on OpenRouter **free** models.
Standard library only, Python 3.10+, POSIX (uses `fcntl` file locks; on other platforms locks become no-ops).

freepipe does not make free models fast or smart. It makes them *usable* for jobs that can
take their time: classify 500 items overnight, score a feed every morning, summarise a backlog.
It does this with a shared rate limiter, honest failure classification, a retry ladder, model health tracking,
and a resumable run directory.

## The problem

Facts about the free tier (verified in testing on one account, Dec 2026, unless flagged):

- 20 requests/minute; 1000 requests/day if the account has at least $10 lifetime credits, otherwise 50/day.
  (The 1000/50 split comes from OpenRouter's documentation; the other numbers were observed.)
- The daily counter is `GET /api/v1/key` -> `data.free_model_daily_requests {used, limit, remaining}`.
  It counts requests that reached a model and lags by up to about 2 minutes. Upstream 429s were not counted.
- Responses carry no `x-ratelimit-*` headers; `Retry-After` was not seen either (so it is honoured only if present).
- Failures come in many shapes: HTTP 429 (your limit, or the provider's shared pool), 402, 401, 502/503,
  HTTP 200 with an `error` object, empty content with `finish_reason: "length"` (reasoning ate `max_tokens`),
  a mid-stream `finish_reason: "error"`, 404 for retired model IDs, pseudo tool calls written as text.
- Free models churn: IDs disappear and quality changes. One model (`google/gemma-4-26b-a4b-it:free`) returned 429 on every request
  for hours. `openrouter/free` is a random router, not a pinnable model.
- Stream stalls (HTTP 200, then minutes of silence) were seen in production earlier. They did **not** reproduce in 16
  later streaming trials, so treat that as *unverified/intermittent*. freepipe uses non-streaming calls with a hard timeout.
- Free endpoints may log your prompts. Do not send secrets or private data you would not give an unknown provider.

## Quick start

```bash
export OPENROUTER_API_KEY=...        # or pass key_file="/path/to/keyfile"
python -m freepipe status            # tier, budget, quarantined models
python -m freepipe models            # live free models + capabilities
python -m freepipe call 'Reply with {"ok": true}' --json
python -m freepipe selftest          # offline check
```

```python
from freepipe import Client, Config, Ladder, Pipeline

cfg = Config.from_env()                     # FREEPIPE_* env vars + OPENROUTER_API_KEY
ladder = Ladder(Client(cfg), config=cfg)    # default models: built-in preference list

SCHEMA = {"type": "object", "required": ["score"], "additionalProperties": False,
          "properties": {"score": {"type": "integer", "minimum": 1, "maximum": 5}}}

with Pipeline("daily-2026-12-10", root="runs") as run:     # lock: a second process gets RunLocked
    run.attach(ladder)                                      # log every model call to events.jsonl
    summary = run.map(items, lambda it: ladder.call_json(
        it["text"], system="Score 1-5. Reply JSON only.", schema=SCHEMA,
        default={"score": 0}).value, key=lambda it: it["id"], max_runtime=1800)
    run.once("posted", lambda: post_report(run.results()))   # at most once per run
    print(run.summary_line())
```

Rerun the same script after a crash, a kill, or `max_runtime`: finished units are skipped, nothing is paid for twice.
A full worked example is in `examples/classify_posts.py` (`--mock` runs it offline).

## Modules

| module | purpose |
|---|---|
| `freepipe.client` | `Client.chat(...)` -> `Result`; classifies every failure into `ErrorClass`; honours `Retry-After`; hard timeouts |
| `freepipe.throttle` | `Throttle` (cross-process sliding window + min spacing, `penalize`, `wait_until_clear`, interactive grace marker) and `DailyBudget` (UTC-day counter, `/key` sync, reserve margin), `mark_interactive()` |
| `freepipe.models` | cached live free list, `ModelCatalog.pick/candidates`, `HealthTracker` quarantine, `DEFAULT_PREFER` |
| `freepipe.ladder` | `Ladder.call_json/call_text`: retry, repair, fallback, default; `Attempt` log |
| `freepipe.validate` | JSON-schema subset validator, `extract_json`, `ValidationError` |
| `freepipe.checkpoint` | `Pipeline`: run dir, `unit`, `map`, `once`, markers, `events.jsonl`, `summary()` |
| `freepipe.bench` | synthetic, budget-capped benchmark (`python -m freepipe.bench`) |
| `freepipe.testing` | in-process fake OpenRouter used by the tests and `selftest` |
| `freepipe.adapters.openclaw` | optional; the core never imports it |

### Error classes

`RATE_LIMIT`, `UPSTREAM_429`, `DAILY_LIMIT`, `NEGATIVE_BALANCE` (402), `AUTH` (401), `MODEL_GONE` (404), `SERVER` (5xx),
`TIMEOUT`, `EMPTY`, `TRUNCATED` (`finish_reason=length`), `BODY_ERROR` (200 + error / `finish_reason=error`), `BAD_JSON`,
`TEXT_TOOL_CALL`, `NETWORK`. Sets: `RETRYABLE` (wait and retry), `FATAL` (auth, billing, daily budget: stop the run),
`SWITCH_MODEL` (`MODEL_GONE`: go to the next model at once). Only model-caused failures count toward quarantine
(`MODEL_GONE, UPSTREAM_429, SERVER, TIMEOUT, EMPTY, BODY_ERROR`); your own rate limit, truncation or network trouble do not.

### The ladder

Per unit of work, for each model in order (primary first, quarantined models skipped):

1. Call. On a retryable failure sleep `backoff` (default 20 s, 60 s, 180 s, +/-25% jitter, never less than `Retry-After`) and retry the same model.
   `UPSTREAM_429` gets one retry only (a shared-pool wall rarely clears in a minute).
2. Empty or truncated reply: double `max_tokens` (up to `max_tokens_cap`) and set reasoning effort to `none`.
3. Invalid output: retry once with the validation error text appended to the prompt.
4. Then the next model. After the last model: return your `default=` value (`StepResult.used_default`) or raise `StepFailed`.

Fatal errors (`AUTH`, `NEGATIVE_BALANCE`, `DAILY_LIMIT`) raise immediately even if a default exists: a default must not hide
a broken key. Total attempts per step are capped (`max_attempts`, default 10). Tools are never sent on JSON steps.
Sleeping is interruptible: `KeyboardInterrupt` works, `freepipe._util.install_signal_handlers()` turns SIGTERM into a clean stop,
and `ladder.set_deadline(seconds)` raises `DeadlineExceeded` instead of sleeping past a deadline. `Pipeline.map` treats
budget/deadline stops as "pause, resume later".

### Checkpoints

```
runs/<run_id>/state.json        per-unit status: pending | ok | failed | skipped
runs/<run_id>/units/<key>.json  one result file per unit (tmp + fsync + rename)
runs/<run_id>/markers/*.done    once-only side effects
runs/<run_id>/events.jsonl      one line per model call; summary() aggregates it
```

A unit counts as done only if its file parses and passes validation, so a torn or invalid file is simply redone.
`once(name, fn)` writes `name.started` then `name.done`; if a process died in between, `if_interrupted="retry"` (default,
at-least-once) or `"skip"` (at-most-once) decides. Use `skip` for posts that must never duplicate.

### Budget

`Client` reserves one request from `DailyBudget` before each call and refunds it for failures that never reached a model.
Default: limit 1000/day, **keep 100** for other consumers, so freepipe stops at 900. Call `client.sync_budget()` at start-up to adopt the server's count
(other tools sharing the key are then accounted for). Set `FREEPIPE_DAILY_LIMIT=50` for accounts under $10 lifetime credits.
The local counter uses UTC days; the server counter's reset time was not independently verified.

## Sharing the account with interactive agents

The limits (20/min, 1000/day) belong to the account, not to freepipe. Anything else that calls OpenRouter on the same
key (an OpenClaw agent answering a person in Slack, a cron agent turn) does **not** pass through freepipe's throttle, so
freepipe protects it by leaving room:

| knob | default | env | effect |
|---|---|---|---|
| `rpm` | 12 | `FREEPIPE_RPM` | batch starts at most 12 requests in any 60 s and >= 5 s apart, so >= 8 req/min stay free (test: `HeadroomAndGraceTests`). Lower it (8-10) if several pipelines run at the same time: they share one throttle file, so the *sum* is capped, not each |
| `daily_keep` | 100 | `FREEPIPE_DAILY_KEEP` | batch stops at `limit - keep` (900 of 1000). Call `client.sync_budget()` first so requests made by other consumers today are counted |
| `grace_secs` | 30 | `FREEPIPE_GRACE_SECS` | **interactive grace**: while `<state_dir>/interactive.touch` was modified less than this many seconds ago, `Throttle.acquire` waits (it does not claim a slot). `0` turns it off |
| `grace_max` | 300 | `FREEPIPE_GRACE_MAX` | one acquire never waits longer than this because of the marker, so a chatty marker cannot starve a batch |
| `grace_file` | `<state_dir>/interactive.touch` | `FREEPIPE_GRACE_FILE` | marker path |

Whoever serves a person announces it with `freepipe.mark_interactive()` (or just `touch ~/.cache/freepipe/interactive.touch`).
The media agent's `media.py request|approve` does that; OpenClaw's own turn start is **not** hooked (an internal
`message:received` hook exists, but installing one changes the live gateway, so it is left to the operator). With
the marker only set after the first model turn, grace covers the follow-up turns of that request, not the first.

Sizing rule of thumb: `interactive_peak_rpm + batch_rpm <= 20`, and `batch_daily_budget + interactive_daily <= 1000 - keep`.
At 12 rpm an interactive request of 2-3 model calls always finds room, even in the middle of a batch.

## Design notes: why slow and serial works

The limits are per account, not per process, so parallelism gains nothing and invites 429 storms. At 12 requests/minute
(5 s spacing) a 150-call job takes 12.5 minutes, cheap for a cron job. Serial processing makes progress easy to persist
after every unit and makes failures attributable to one request. A failed call costs a pause, not a restart, because the
checkpoint directory remembers everything that finished.

## Rules that worked (from the benchmark)

- Reasoning effort `none` or `low`; `max_tokens` at least 4096 (8192 for long outputs). One model (`nemotron-3.5-lightning`) burns its whole budget on reasoning unless effort is `none`.
- Never leave tools enabled on a "produce the final JSON" step. Models that were allowed tools often called them again instead of answering.
- Validate output with a script, not with a hope. Retry after a pause on empty or length-truncated replies.
- Pin models. Built-in preference order (`DEFAULT_PREFER`, a default you can override): `nvidia/nemotron-3-ultra-550b-a55b:free`,
  `meta/muse-ember-1.1:free`, `nvidia/nemotron-3.5-lightning:free`, `nvidia/nemotron-3.5-super-vl:free`.
  These were measured on 3-6 samples per cell at one time of day. Re-run `python -m freepipe.bench` before trusting them; the list will go stale.
- Hard per-request timeout (default 120 s) and treat a timeout as retryable.

## Running from cron or systemd

freepipe is plain Python, so any scheduler works. Give the job a stable `run_id` per period so reruns resume:

```cron
# every morning 07:00; if the day's run is unfinished at 07:30 the next trigger resumes it
0 7 * * *   /usr/bin/python3 /opt/jobs/daily.py --key-file /path/to/keyfile >> /var/log/daily.log 2>&1
```
Keep the key out of the crontab: read it from a file (`Config(key_file=...)` or `python daily.py --key-file ~/.config/openrouter/key`).
Use `RunLocked` (from `with Pipeline(...)`) to make overlapping triggers harmless. For systemd, a `.timer` plus a `Type=oneshot` service works the same;
`TimeoutStopSec` plus `install_signal_handlers()` makes `systemctl stop` finish the current unit cleanly. Use `max_runtime` so a job
ends before the scheduler's own timeout.

### OpenClaw (optional)

Run the pipeline as a *command job* (no agent model in the loop) and let the scheduler deliver stdout:

```python
from freepipe.adapters.openclaw import config_with_key_file, run_command_job

def job():
    cfg = config_with_key_file()                  # ~/.config/openrouter/key, never printed
    ...build ladder + pipeline, run.map(...)...
    return run.summary_line() if had_news else None   # None -> prints NO_REPLY

raise SystemExit(run_command_job(job))
```

## Configuration

`Config` dataclass; every field has a `FREEPIPE_<NAME>` environment variable (`FREEPIPE_RPM=10`, `FREEPIPE_BACKOFF=10,30,90`, ...).
State (throttle, budget, health, model cache) lives under `FREEPIPE_STATE_DIR` (default `~/.cache/freepipe`) and is shared by all processes.
The API key is read from `api_key`, then `key_file`, then `OPENROUTER_API_KEY`; it is never logged and is redacted from error text.

## Tests

```bash
python -m unittest discover -s tests -t .      # offline, ~10 s; no network
python examples/live_smoke.py --key-file ...   # live, <= 15 requests, not part of the tests
```

## Limitations

- Non-streaming only. A model that takes more than `timeout` seconds to answer is treated as timed out.
- The timeout bounds each socket operation and, between reads, the total body time; a trickling server can overshoot by up to one socket timeout.
- The `Retry-After` header and the exact wording of upstream/daily 429 bodies are classified heuristically (provider metadata present = upstream; "per day"/"daily" in the message = daily).
- Quarantine uses consecutive failures, not rates; one flaky-but-working model can keep resetting its streak.
- `free_model_daily_requests` lags; the local counter fills the gap but can drift if other tools use the same key without calling `sync_budget()`.
- Free-tier data may be logged or used for training by providers.

## License

MIT (placeholder: replace `<year> <author>` in `LICENSE`).
