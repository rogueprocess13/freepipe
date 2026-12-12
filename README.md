# freepipe

freepipe runs batch jobs on the free models of OpenRouter. The jobs are slow, and they save their progress.

freepipe uses only the Python standard library. It needs Python 3.10 or newer. It needs a POSIX system (Linux or macOS) because it uses `fcntl` file locks. On other systems, the locks do nothing.

freepipe does not make free models fast or smart. It makes them usable for jobs that can take their time. For example, it can classify 500 items overnight, score a feed every morning, or summarize a backlog.

freepipe has these parts:

- A rate limiter that all of your processes share. A rate limit is the number of requests that you can send in a set time.
- A list of failure types, so that each failure gets the right response.
- A retry ladder. This is a fixed order of retries and fallbacks.
- A health record for each model.
- A run directory. A job that stops can start again from this directory.

## The problem

These facts about the free tier come from tests on one account in December 2026. If a fact comes from another source, the text says so.

- The limit is 20 requests a minute. The daily limit is 1000 requests if the account has at least $10 of lifetime credits. Otherwise the daily limit is 50. The 1000 and 50 numbers come from the OpenRouter documentation. We observed the other numbers.
- The daily counter is at `GET /api/v1/key`, in `data.free_model_daily_requests {used, limit, remaining}`. It counts the requests that reached a model. It can lag by up to about 2 minutes. It did not count upstream 429s. (Upstream means the provider behind OpenRouter. HTTP 429 means too many requests.)
- Responses have no `x-ratelimit-*` headers. We did not see a `Retry-After` header. freepipe obeys `Retry-After` if it is present.
- Failures have many forms:
  - HTTP 429. The cause is your own limit, or the shared pool of the provider.
  - HTTP 402, 401, 502 and 503.
  - HTTP 200 with an `error` object in the body.
  - Empty content with `finish_reason: "length"`. In this case, the reasoning used all of `max_tokens`.
  - A `finish_reason: "error"` in the middle of a stream.
  - HTTP 404 for a model ID that no longer exists.
  - Pseudo tool calls that the model wrote as plain text.
- Free models change often. Model IDs disappear, and quality changes. One model (`google/gemma-4-26b-a4b-it:free`) returned 429 on every request for hours. `openrouter/free` is a random router. You cannot pin it to one model.
- We saw stream stalls in production earlier. A stall is an HTTP 200 reply that is followed by minutes of silence. We did not see a stall in 16 later streaming tests. Treat stalls as unverified and intermittent. freepipe does not stream. It makes non-streaming calls with a hard timeout.
- Free endpoints can log your prompts. Do not send secrets or private data. Treat the provider as a stranger.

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

A job can crash, or you can stop it, or it can reach `max_runtime`. Run the same script again. freepipe skips the finished units, so you do not pay for them twice.

The file `examples/classify_posts.py` is a full worked example. The `--mock` option runs it offline.

## Modules

- `freepipe.client`: `Client.chat(...)` returns a `Result`. It puts every failure into an `ErrorClass`. It obeys `Retry-After`. It uses hard timeouts.
- `freepipe.throttle`: `Throttle` limits requests across processes with a sliding window and a minimum gap between requests. It also has `penalize`, `wait_until_clear`, and the interactive grace marker. `DailyBudget` counts requests per UTC day. It syncs with `/key` and keeps a reserve. `mark_interactive()` sets the grace marker.
- `freepipe.models`: a cached list of live free models, `ModelCatalog.pick` and `ModelCatalog.candidates`, `HealthTracker` (which quarantines bad models), and `DEFAULT_PREFER`.
- `freepipe.ladder`: `Ladder.call_json` and `Ladder.call_text`. They retry, repair, fall back, and return a default. `Attempt` is the log of one try.
- `freepipe.validate`: a validator for a subset of JSON Schema, `extract_json`, and `ValidationError`.
- `freepipe.checkpoint`: `Pipeline` has the run directory, `unit`, `map`, `once`, markers, `events.jsonl`, and `summary()`.
- `freepipe.bench`: a synthetic benchmark with a request cap. Run it with `python -m freepipe.bench`.
- `freepipe.testing`: a fake OpenRouter that runs in the same process. The tests and `selftest` use it.
- `freepipe.adapters.openclaw`: optional. The core code never imports it.

### Error classes

freepipe uses these error classes:

- `RATE_LIMIT`
- `UPSTREAM_429`
- `DAILY_LIMIT`
- `NEGATIVE_BALANCE` (HTTP 402)
- `AUTH` (HTTP 401)
- `MODEL_GONE` (HTTP 404)
- `SERVER` (5xx)
- `TIMEOUT`
- `EMPTY`
- `TRUNCATED` (`finish_reason=length`)
- `BODY_ERROR` (HTTP 200 with an error, or `finish_reason=error`)
- `BAD_JSON`
- `TEXT_TOOL_CALL`
- `NETWORK`

The classes form three sets:

- `RETRYABLE`: wait, then try again.
- `FATAL`: stop the run. These are auth, billing, and the daily budget.
- `SWITCH_MODEL`: this holds `MODEL_GONE`. Go to the next model at once.

Quarantine means that freepipe skips a model for a while. Only failures that the model causes count toward quarantine. These are `MODEL_GONE`, `UPSTREAM_429`, `SERVER`, `TIMEOUT`, `EMPTY` and `BODY_ERROR`. Your own rate limit, a truncated reply, and network trouble do not count.

### The ladder

The ladder works on one unit of work at a time. It tries each model in order. The primary model comes first, and it skips quarantined models. For each model:

1. Call the model. If the failure is retryable, sleep for the backoff time and retry the same model. The default backoff is 20 s, then 60 s, then 180 s. Each wait has a random change of up to 25% (jitter). A wait is never shorter than `Retry-After`. `UPSTREAM_429` gets one retry only, because a wall in the shared pool rarely clears in a minute.
2. If the reply is empty or truncated, double `max_tokens` (up to `max_tokens_cap`) and set the reasoning effort to `none`.
3. If the output is not valid, retry once. Add the validation error text to the prompt.
4. Then go to the next model. After the last model, return your `default=` value (`StepResult.used_default`), or raise `StepFailed`.

Fatal errors (`AUTH`, `NEGATIVE_BALANCE`, `DAILY_LIMIT`) raise at once, even if you set a default. A default must not hide a broken key.

The number of attempts for each step has a cap. The option is `max_attempts`, and the default is 10. freepipe never sends tools on a JSON step.

You can interrupt a sleep. `KeyboardInterrupt` works. `freepipe._util.install_signal_handlers()` turns SIGTERM into a clean stop. `ladder.set_deadline(seconds)` raises `DeadlineExceeded`, so the ladder does not sleep past a deadline. `Pipeline.map` treats a budget stop or a deadline stop as a pause. You can resume later.

### Checkpoints

A checkpoint is a saved result that lets a job resume. The run directory looks like this:

```
runs/<run_id>/state.json        per-unit status: pending | ok | failed | skipped
runs/<run_id>/units/<key>.json  one result file per unit (tmp + fsync + rename)
runs/<run_id>/markers/*.done    once-only side effects
runs/<run_id>/events.jsonl      one line per model call; summary() aggregates it
```

A unit counts as done only if its file parses and passes validation. If a file is torn or not valid, freepipe does the unit again.

`once(name, fn)` writes `name.started`, then `name.done`. A process can die between these two writes. In that case, the `if_interrupted` option decides what happens:

- `"retry"` is the default. The action runs at least once, so it can run twice.
- `"skip"` runs the action at most once.

Use `"skip"` for posts that must never appear twice.

### Budget

`Client` reserves one request from `DailyBudget` before each call. If the failure never reached a model, `Client` gives the request back.

The default limit is 1000 requests a day. The default reserve (`daily_keep`) is 100 requests for other users of the key. So freepipe stops at 900.

At start-up, call `client.sync_budget()`. It adopts the count of the server, so requests from other tools that share the key are counted. If your account has less than $10 of lifetime credits, set `FREEPIPE_DAILY_LIMIT=50`.

The local counter uses UTC days. We did not confirm when the counter of the server resets.

## Sharing the account with interactive agents

The limits (20 a minute and 1000 a day) belong to the account, not to freepipe. Other programs can call OpenRouter with the same key. For example, an OpenClaw agent can answer a person in Slack, or a cron job can run an agent turn. These calls do not pass through the throttle of freepipe. So freepipe leaves room for them.

These settings control the room:

- `rpm`
  - Default: 12. Environment variable: `FREEPIPE_RPM`.
  - A batch starts at most 12 requests in any 60 seconds. The requests are at least 5 seconds apart. So at least 8 requests a minute stay free. The test `HeadroomAndGraceTests` covers this.
  - If several pipelines run at the same time, lower this to 8 or 10. They share one throttle file. So the total is capped, not each pipeline.
- `daily_keep`
  - Default: 100. Environment variable: `FREEPIPE_DAILY_KEEP`.
  - A batch stops at `limit - keep`, which is 900 of 1000. Call `client.sync_budget()` first. Then requests that other users made today are counted.
- `grace_secs`
  - Default: 30. Environment variable: `FREEPIPE_GRACE_SECS`.
  - This is the interactive grace time. The marker file is `<state_dir>/interactive.touch`. If the file changed less than this many seconds ago, `Throttle.acquire` waits. It does not claim a slot. The value `0` turns this off.
- `grace_max`
  - Default: 300. Environment variable: `FREEPIPE_GRACE_MAX`.
  - Because of the marker, one acquire never waits longer than this. So a marker that changes often cannot starve a batch.
- `grace_file`
  - Default: `<state_dir>/interactive.touch`. Environment variable: `FREEPIPE_GRACE_FILE`.
  - This is the path of the marker file.

The program that serves a person must set the marker. It calls `freepipe.mark_interactive()`, or it runs `touch ~/.cache/freepipe/interactive.touch`.

The media agent in our setup does this in `media.py request|approve`. We did not hook the turn start of OpenClaw. OpenClaw has an internal `message:received` hook, but a new hook changes the live gateway. So the operator must decide to add it.

The marker is set only after the first model turn. So the grace time covers the follow-up turns of a request, but not the first turn.

Use this rule to plan the size: `interactive_peak_rpm + batch_rpm <= 20`, and `batch_daily_budget + interactive_daily <= 1000 - keep`. At 12 requests a minute, an interactive request of 2 or 3 model calls always finds room, even in the middle of a batch.

## Design notes: why slow and serial works

The limits belong to the account, not to a process. So parallel calls gain nothing, and they cause bursts of 429 errors.

At 12 requests a minute (5 seconds apart), a job of 150 calls takes 12.5 minutes. That is cheap for a cron job.

Serial work makes it easy to save progress after every unit. It also makes each failure belong to one request. A failed call costs a pause, not a restart. The checkpoint directory remembers everything that finished.

## Rules that worked (from the benchmark)

- Set the reasoning effort to `none` or `low`. Set `max_tokens` to at least 4096 (8192 for long outputs). One model (`nemotron-3.5-lightning`) uses its whole budget on reasoning unless the effort is `none`.
- Never leave tools on for a step that must produce the final JSON. Models that had tools often called them again, and did not answer.
- Validate the output with a script. Do not hope that it is right. If a reply is empty or cut off by length, wait, then retry.
- Pin your models. The built-in order of preference is `DEFAULT_PREFER`. You can override it. The order is:
  1. `nvidia/nemotron-3-ultra-550b-a55b:free`
  2. `meta/muse-ember-1.1:free`
  3. `nvidia/nemotron-3.5-lightning:free`
  4. `nvidia/nemotron-3.5-super-vl:free`
- We measured this order with 3 to 6 samples for each case, at one time of day. Run `python -m freepipe.bench` again before you trust it. The list will go out of date.
- Set a hard timeout for each request. The default is 120 s. Treat a timeout as retryable.

## Running from cron or systemd

freepipe is plain Python, so any scheduler works. Give the job a stable `run_id` for each period. Then a rerun resumes the same run.

```cron
# every morning 07:00; if the day's run is unfinished at 07:30 the next trigger resumes it
0 7 * * *   /usr/bin/python3 /opt/jobs/daily.py --key-file /path/to/keyfile >> /var/log/daily.log 2>&1
```

Keep the key out of the crontab. Read it from a file. Use `Config(key_file=...)`, or run `python daily.py --key-file ~/.config/openrouter/key`.

Use `RunLocked` (from `with Pipeline(...)`) so that overlapping triggers do no harm.

For systemd, use a `.timer` and a `Type=oneshot` service. `TimeoutStopSec` and `install_signal_handlers()` let `systemctl stop` finish the current unit cleanly. Set `max_runtime` so that a job ends before the timeout of the scheduler.

### OpenClaw (optional)

Run the pipeline as a command job. A command job has no agent model in the loop. The scheduler delivers the output.

```python
from freepipe.adapters.openclaw import config_with_key_file, run_command_job

def job():
    cfg = config_with_key_file()                  # ~/.config/openrouter/key, never printed
    ...build ladder + pipeline, run.map(...)...
    return run.summary_line() if had_news else None   # None -> prints NO_REPLY

raise SystemExit(run_command_job(job))
```

## Configuration

`Config` is a dataclass. Every field has an environment variable named `FREEPIPE_<NAME>`. Two examples are `FREEPIPE_RPM=10` and `FREEPIPE_BACKOFF=10,30,90`.

All processes share the state. State means the throttle, the budget, the model health, and the model cache. It lives in `FREEPIPE_STATE_DIR`. The default is `~/.cache/freepipe`.

freepipe reads the API key from `api_key`, then `key_file`, then `OPENROUTER_API_KEY`. It never logs the key. It removes the key from error text.

## Tests

```bash
python -m unittest discover -s tests -t .      # offline, ~10 s; no network
python examples/live_smoke.py --key-file ...   # live, <= 15 requests, not part of the tests
```

## Limitations

- freepipe does not stream. If a model takes longer than `timeout` seconds to answer, freepipe treats the call as timed out.
- The timeout limits each socket operation. It also limits the total body time between reads. A server that sends data very slowly can run over by up to one socket timeout.
- freepipe classifies the `Retry-After` header and the text of upstream and daily 429 bodies by rules of thumb. If the body has provider metadata, the 429 is upstream. If the message says "per day" or "daily", the 429 is a daily limit.
- Quarantine counts failures in a row. It does not use failure rates. A model that is flaky but works can keep resetting its streak.
- `free_model_daily_requests` lags. The local counter fills the gap. It can drift if other tools use the same key and do not call `sync_budget()`.
- Providers can log free-tier data. They can also use it for training.

## License

MIT. See the file `LICENSE`.
