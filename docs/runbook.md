# Operational Runbook

## Health Checks

Check the service with:

```bash
curl -i https://localhost/api/health
```

The backend publishes no host port -- nginx is the only way in, so every
command here goes through `/api/`. Against a local stack serving a
mkcert-minted certificate, add `-k`: browsers trust that CA after
`mkcert -install`, but curl on Windows fails the revocation check
(`CRYPT_E_NO_REVOCATION_CHECK`) rather than the trust check. To skip TLS
entirely, address the backend from inside the stack:

```bash
docker compose exec backend curl -i http://localhost:8000/health
```

A healthy service returns HTTP 200:

```json
{"status":"ok","db":true,"agent":true,"earthdata_mcp":"ready"}
```

A degraded service returns HTTP 503 and names the failed dependency:

```json
{"status":"degraded","db":false,"agent":true,"earthdata_mcp":"connecting","db_error":"connection refused"}
```

`db=false` means the backend could not run `SELECT 1` through the PostgreSQL pool within the health timeout. `agent=false` means the FastAPI process has not successfully initialized the supervisor agent. `earthdata_mcp` is `connecting` / `ready` / `unavailable` / `incompatible` — it does not affect the HTTP status code, since the satellite path degrades independently of ground/EPA features (see the main README's MCP-joining doc).

## Metrics

Prometheus-compatible metrics are served at the backend's `/metrics`, reachable only inside the compose network. nginx returns 404 for `/api/metrics`, so they are never public. Read them by hand with:

```bash
docker compose exec backend curl -s localhost:8000/metrics
```

or start with `docker-compose.debug.yml` and use `curl http://127.0.0.1:8000/metrics`.

For history, dashboards and alerts, start the `observability` profile; see [`observability/README.md`](../observability/README.md).

Key metrics:

- `http_requests_total`: request volume by method, route path, and status code. A normal local development baseline is low and bursty.
- `http_request_duration_seconds`: request latency by method and route path. Health and metrics should usually stay well below 1 second.
- `harmony_fetch_duration_seconds`: end-to-end Harmony submission, polling, and download duration. Remote data jobs can take seconds to minutes depending on NASA service load and granule size.
- `harmony_timeouts_total`: Harmony jobs that exceeded the configured processing timeout. Normal value is 0.
- `cache_hits_total` / `cache_misses_total`: hits by `cache_level`, misses that fell through to a remote fetch. Repeated identical satellite requests should produce hits; new collection/time/bbox requests raise misses.
- `cube_store_bytes` / `cube_evictions_total`: on-disk size of the T52 cube cache and how often it evicts to stay under `CUBE_STORE_MAX_BYTES` (see "Cube cache" below).
- `cube_index_hits_total` / `cube_index_misses_total` / `cube_index_invalidations_total`: T54 handle→cube index — cubes served with no re-verify round-trip, lookups that fell through to verify-first, and indexed cubes dropped because a re-verify delivered different content.
- `pipeline_phase_duration_seconds`: wall-clock duration of one retrieval/visualization pipeline phase, by `phase`.
- `llm_tokens_total`: provider tokens billed for chat completions, by `model`, `agent_type`, `feature`, `step` and `kind`. `feature` is what a person started (`chat`, `document`, `rewrite`, `review`, `document_job`) and `step` what the model was doing (`supervisor`, `summary`, `explore`, `workflow`, `outline`, `writer`, `reviewer`); `unknown` in either means a call made outside every charged scope, so an entry point or call site is missing one (`Backend/tta_backend/infrastructure/llm_usage.py`). `agent_type` is the role the model was built for. `cache_read` and `cache_creation` are the **parts** of `input` read from and written to the provider prompt cache, not additions to it, so do not sum the kinds. The prompt-cache hit rate for a model is `cache_read / input`; a persistently low ratio means something is breaking the cached prefix. A model that has never been called has no series, since model ids are configuration rather than a closed vocabulary.
- `llm_usage` (Postgres table): one row per model call with the same feature, step, model and token counts, and no user, conversation or text, so rows outlive deleted conversations and nothing prunes them. Rows are buffered in the backend and written every 10 seconds; a failed write is retried, and `llm_usage_rows_dropped_total` counts rows lost when the buffer (10,000 rows) is full. The LLM cost dashboard's totals and breakdowns read this table, so they are exact for any range, unlike the 15 days Prometheus keeps.
- `db_pool_connections_active`: active PostgreSQL connections in the shared backend pool. It should stay below `DB_POOL_MAX_SIZE`.
- `harness_steps_total`: harness steps by `kind` (`use`, `ask`, `agent`, `workflow`, `stop`, `explore`), `capability` (a registered capability name, or `none`), `status` (`done`, `failed`, `skipped`, `waiting`) and `failure_category` (a failure category on a failed step, `none` otherwise). Counted from the same entry the trace stores, so it agrees with `harness_trace_entries`. Every registered capability has a zero `use`/`done` series from startup.
- `harness_step_duration_seconds`: tool latency, by `kind`, `capability` and `status`. A `workflow` step's time includes the steps inside it, so compare durations within one `kind`. A `waiting` step times only the submission; the wait for the job is in `harmony_fetch_duration_seconds`.
- `harness_runs_total` / `harness_run_duration_seconds`: runs by `mode_kind` (`validated`, `draft`, `exploratory`), `nested` (`true` for a child run) and the `status` they finished or paused in. Pauses (`needs_input`, `waiting`) are counted under their own status; a resumed run that finishes is counted again, and its duration includes the pause.
- `mcp_tool_call_duration_seconds`: one MCP round trip, by `tool` and `outcome`: `ok` (the transport answered; an error inside the reply is classified later), `unavailable` (transport failure, timeout or the circuit breaker), `cancelled` or `error`.

Every duration histogram here has buckets reaching at least 10 minutes (`harmony_fetch_duration_seconds` reaches 30), so a percentile above 10 seconds is measured rather than capped. `POST /chat` only accepts a message and returns 202; the turn itself streams over `GET /chat/{thread_id}/stream`, and its length is best read from `harness_run_duration_seconds{nested="false"}`.

## Harmony Thread Pool Exhaustion

Look for repeated Harmony timeout warnings with the structured event `harmony_job_timeout`, especially when `elapsed_seconds` is near the configured Harmony processing timeout. If these appear alongside long-running requests and no successful `harmony_fetch_duration_seconds` observations, the Harmony wait/download worker may be saturated or stalled.

Useful fields:

- `job_url`: Harmony job status URL.
- `thread_id`: application conversation thread affected by the stalled request.
- `elapsed_seconds`: time spent waiting before the timeout.

## Canceling Stalled Requests

A long-running satellite retrieval surfaces as a job and can be cancelled directly — from the Jobs panel, or:

```bash
curl -X POST "https://localhost/api/jobs/<job_handle>/cancel" \
  -H "Authorization: Bearer <token>"
```

A chat turn that is not a job is stopped by thread, which is what the Stop button calls. The turn is cancelled wherever it is running — including on another replica — and any provider retrievals it orphaned are cancelled with it:

```bash
curl -X POST "https://localhost/api/chat/<thread_id>/stop"   -H "Authorization: Bearer <token>"
```

A 404 means no turn is running on that thread. Every turn is bounded by `CHAT_TURN_TIMEOUT_SECONDS` (default 1800s) regardless, so nothing hangs indefinitely.

Restarting the backend also ends in-flight turns, but no longer silently: shutdown drains, writing an `interrupted` terminal entry to every live stream so readers are told rather than left spinning.

```bash
docker compose restart backend
```

Conversation history already committed to PostgreSQL remains available after restart.

## Detached Chat Turns

A chat turn runs independently of the connection that started it: `POST /api/chat` returns 202 with a `turn_id`, and all narration arrives over `GET /api/chat/<thread_id>/stream`. Switching sessions, reloading the page or sleeping a laptop costs a reader its place in the stream, never the turn.

This depends on the `redis` service. While Redis is unreachable chat returns **503** — deliberately, since Redis carries every event, the one-turn-per-thread claim and the stop signal. Check it first when chat is down but the rest of the app is up:

```bash
docker compose exec redis redis-cli ping
```

**One turn per thread.** A second send while a turn runs is answered 409 naming the running turn, so a second tab joins it rather than forking a second agent run onto one conversation. A thread whose owning replica was killed outright holds its claim for up to `CLAIM_TTL_SECONDS` (30s) before it lapses on its own; nothing needs doing.

**Rolling back.** Set `CHAT_DETACHED_TURNS_ENABLED=0` and restart the backend. The frontend branches on the response — 200 with a stream against 202 with JSON — so the shipped bundle serves either and no image is rebuilt.

```bash
CHAT_DETACHED_TURNS_ENABLED=0 docker compose up -d backend
```

**Deploy ordering matters in the other direction.** A backend running the new protocol against a frontend bundle that predates it leaves the chat bubble spinning forever: the old bundle reads the 202's JSON body into an SSE parser and finds no events. Deploy the frontend first, or set `CHAT_DETACHED_TURNS_ENABLED=0` on the backend until it has:

```bash
docker compose build frontend && docker compose up -d frontend
docker compose build backend  && docker compose up -d backend
```

Note that `docker compose up -d <service>` also recreates any *dependency* whose
image has changed, so `up -d frontend` can silently redeploy the backend under
you. Confirm what is actually running rather than what you asked for:

```bash
docker inspect tta-backend --format '{{.State.StartedAt}} {{.Image}}'
```

**What a deploy does to a turn that is running.** On SIGTERM the backend stops
accepting, waits up to `--timeout-graceful-shutdown` (5s) for in-flight
requests, then runs the drain: every turn still producing is marked
`interrupted` with reason `shutdown`, its thread's claim is released and its
provider jobs are deliberately left alone (the user will retry, and the cached
retrievals are worth more to that retry than the provider capacity). The whole
sequence is budgeted by `stop_grace_period: 30s`; a full shutdown under load
was measured at **8.6s**, so Docker's 10s default is not enough.

Three settings make this work and all three are load-bearing:

| Setting | Where | Why |
|---|---|---|
| `exec uvicorn` | `Backend/Dockerfile` | Without it `sh` is PID 1 and never forwards SIGTERM, so uvicorn is killed outright and none of the below runs |
| `--timeout-graceful-shutdown 5` | `Backend/Dockerfile` | The GET carrying a turn is in-flight for the whole turn and ends only when the drain marks it, which happens *after* this wait. Unbounded, the two wait for each other |
| `stop_grace_period: 30s` | `docker-compose.yml` | The sequence above is a sum, and Docker's 10s default SIGKILLs it partway |

A reader watching a turn when the backend goes down has its connection severed
before the `interrupted` entry is written, so it shows "Connection lost" with a
**Reload session** button; reloading reattaches and delivers the real ending
("The server restarted before this answer finished"). Deploys log one
`CancelledError: Task cancelled, timeout graceful shutdown exceeded` traceback
per open stream — that is uvicorn cutting the SSE connections at the 5s bound,
and it is expected.

**A replica that is killed outright** (SIGKILL, OOM) writes nothing. Its
readers are told `interrupted` with reason `stale` about 30s after the last
frame, and the thread's claim lapses on its own at `CLAIM_TTL_SECONDS` —
measured at **31s** — after which the thread accepts new messages normally.
Nothing needs doing.

**Why a thread can be missing from "Recent analyses".** Two different facts
about a thread are recorded at two different times. `session_metadata` is
written when the message is posted, because it is the only record of who owns
the thread and both the reattach stream and stop refuse without it;
`first_frame_at` is stamped when that thread's turn first produces a frame.
`GET /sessions` lists a thread that has that stamp **or** a checkpoint row:
the fast path narrates long before it checkpoints, and a supervisor turn
stopped early checkpoints the question without ever narrating, so neither
fact alone covers both routes. A turn that produced neither therefore leaves
an unlisted thread — still reachable by id, still deletable, just not in the
sidebar. Before this, every such thread showed up as a titled row over an
empty conversation, because the fast path writes the transcript once, at the
end of the turn.

How many threads are hidden this way:

```bash
docker compose exec db psql -U postgres -d talking_to_air_memory   -c "SELECT count(*) FROM session_metadata WHERE first_frame_at IS NULL"
```

The column is added on startup and backfilled from `created_at` **once**, on
the run that adds it — so threads that predate it all keep listing. The
backfill is guarded on the column not already existing: making it
unconditional would relist every empty thread on the next restart.

**Why a thread moved in the list.** The sidebar is ordered by when a thread
was last *used*, not when it was created: `last_event_at` is stamped from the
same first frame, on every turn rather than only the thread's first. A thread
you replied to this morning sorts above one you started yesterday and
abandoned.

`last_event_at` is added on startup and, unlike `first_frame_at`, is **never
backfilled** — the listing falls back `last_event_at → first_frame_at →
created_at`, so a thread with an empty column still sorts by the newest fact
it has. Do not add a backfill: it would have to be guarded the same way, and
an unguarded one resets the stamp of every thread whose turn was running
across the restart, dropping live conversations down the list. Threads still
sorting on the fallback:

```bash
docker compose exec db psql -U postgres -d talking_to_air_memory   -c "SELECT count(*) FROM session_metadata WHERE last_event_at IS NULL"
```

**Why an old thread is not in the list until "Load older analyses".**
`GET /sessions` returns one page (default 50, `?limit=` capped at 100) plus a
`next_cursor`; the sidebar fetches the next page only when asked. Pages are
cut by key — the `(recency, thread_id)` of the last row — not by offset, so a
thread used between two page fetches is not repeated or skipped at a
boundary. One consequence: a thread on a page not yet loaded that is used
from **another tab or device** moves above the cursor and will not arrive on
a later page; it appears on the next reload. The listing is served by
`idx_session_metadata_user_recency`, built on startup on the exact ORDER BY
expression — if that expression changes, the index must change with it or
every sidebar load goes back to sorting the user's whole history.

## Document Jobs

A background worker inside the backend carries out the steps of long documents. Its state is saved in the `document_jobs` and `document_job_steps` tables, so a restart continues where it stopped. `DOCUMENT_JOBS_WORKER=0` keeps a process from working on any.

`GET /health` reports `document_jobs`: `running`, `off` (switched off, or not started yet) or `stopped` (the worker ended; the backend log has the error, and restarting the backend starts it again). It does not make the check fail, since chat works without it.

- `document_jobs_last_look_timestamp_seconds`: when the worker last asked the database for a step and was answered, or found every slot busy. It moves every few seconds, so `time() - document_jobs_last_look_timestamp_seconds` over a few minutes means nothing is being picked up. It is 0 in a process whose worker is off or has not reached the database yet, so leave those out of an alert: `time() - (document_jobs_last_look_timestamp_seconds > 0)`.
- `document_job_steps_in_progress`: steps being worked on now, by `kind`.
- `document_job_steps_left_total`: steps left by `kind` and `status`. A rise in `gap` means documents are losing evidence. A waiting step is counted at every check.
- `document_job_claims_after_death_total`: steps picked up again after a crash, an error or running past the 30 minute limit. A steady rise means a step keeps failing.

Steps that are not finished, longest unchanged first:

```sql
SELECT j.id AS job, s.id AS step, s.kind, s.status, s.attempts, s.next_check_at, s.claimed_until, s.reason
FROM document_job_steps s JOIN document_jobs j ON j.id = s.job_id
WHERE j.status = 'running' AND s.status NOT IN ('done', 'gap')
ORDER BY s.updated_at LIMIT 50;
```

A step `waiting` for a download is checked every few minutes and given up after three days. A `running` step whose `claimed_until` has passed is picked up again by itself.

To try the worker by hand, `docker exec tta-backend python scripts/try_document_job.py start` makes a three-step job that downloads real data; `watch` shows its steps and `remove` deletes it.

## Cube Cache

The T52 cube cache (`cube_store` volume) holds opened-and-reduced Zarr cubes, keyed so it self-invalidates when the underlying export changes. It evicts on its own — LRU by last access, run before every write — to stay under `CUBE_STORE_MAX_BYTES` (default 4 GiB); no manual pruning endpoint exists or is needed. Watch `cube_store_bytes` and `cube_evictions_total` in `/metrics` to see it working.

To force a full reset (e.g. after a schema-incompatible code change), stop the stack and drop the volume:

```bash
docker compose down
docker volume ls --filter name=cube_store   # find the actual name (prefixed with the compose project)
docker volume rm <name-from-above>
```

`docker compose down -v` wipes this along with every other named volume (Postgres, overlay store, frame store) — prefer the single `docker volume rm` above unless you actually want a clean slate everywhere.
