# Talking to Air

**Talking to Air** is an AI-powered conversational interface for querying, visualizing, and analyzing atmospheric data from NASA satellite missions and EPA ground sensors. Ask natural-language questions about air quality and get interactive maps, trend plots, vertical profiles, and statistical summaries drawn from real observations.

## How it works

A React frontend talks to a FastAPI backend over a streamed (SSE) `/chat` endpoint. A **supervisor** agent routes each query to one of two subagents: a **satellite** agent that retrieves NASA data on demand through the [earthdata-retrieval MCP](https://github.com/TPatel1208/harmony-retrieval-mcp) (a separate stack, with size-gated "safe retrieval"), and a **ground-sensor** agent that queries the EPA AQS API. PostgreSQL holds conversation memory (one thread per session) and a chart/artifact index. Each agent's provider and model are configuration entries resolved through a single model factory, so switching providers is an environment change, not a code change.

That's the whole picture you need to run it. For internals — storage layout, operational runbook, design notes — see [`docs/`](docs/).

---

## Prerequisites

- [Docker Desktop](https://www.docker.com/products/docker-desktop/)
- [mkcert](https://github.com/FiloSottile/mkcert#installation) — mints the locally-trusted cert the frontend serves over HTTPS
- [Google AI Studio API key](https://ai.google.dev/) — `GOOGLE_API_KEY` (every agent uses this by default)
- [NASA Earthdata account](https://urs.earthdata.nasa.gov/) — username + password
- [EPA AQS API key](https://aqs.epa.gov/aqsweb/documents/data_api.html) — email + key
- Optional: the [harmony-retrieval-mcp](https://github.com/TPatel1208/harmony-retrieval-mcp) stack, for satellite data — see [`docs/mcp-setup.md`](docs/mcp-setup.md). Ground/EPA features work without it, and `scripts/provision.sh` means you no longer need to build it just to start this stack.
- Optional: [LangSmith API key](https://smith.langchain.com/) for tracing

---

## Quick Start

1. **Clone and configure:**
   ```bash
   git clone https://github.com/TPatel1208/Talking-To-Air.git
   cd Talking-To-Air
   cp .env.example .env
   ```
   Fill in `.env` — see [Environment Variables](#environment-variables) below.

2. **Create the shared Docker resources (one-time):**
   ```bash
   ./scripts/provision.sh
   ```
   `docker-compose.yml` joins a network (`earthdata_net`) and a volume (`earthdata_data`) as `external`, which means compose will not create them and refuses to start until they exist. This script creates both. It is idempotent, and a no-op if the `harmony-retrieval-mcp` stack already made them — running that stack first also works, but is no longer required. Needed even for ground/EPA-only use.

3. **Set up local HTTPS (one-time, required):**
   ```bash
   ./scripts/setup-tls.sh
   ```
   Trusts a local CA via mkcert and writes `Frontend/certs/tls.crt` / `Frontend/certs/tls.key`, which compose mounts into nginx at `/etc/nginx/certs`. The keypair is *mounted, not baked* — the frontend image builds fine without it; only `docker compose up` needs it. If you skip this step the frontend container stops on start and tells you so.

4. **Build and start:**
   ```bash
   docker compose up --build
   ```

5. **Open the chat interface** — https://localhost. It opens on a sign-in screen; these are app-level accounts in this stack's own Postgres, unrelated to the Earthdata/EPA credentials above. Click "Create account" the first time.

   Also available through nginx: health check at `/api/health`, open; interactive API docs at `/api/docs`, which require a signed-in session (they return `401` otherwise). The backend publishes no host port of its own — everything goes through the edge (see [Deploying](#deploying)).

6. **Subsequent starts** (no rebuild unless dependencies changed): `docker compose up`
7. **Stop and wipe volumes:** `docker compose down -v`

---

## Environment Variables

Copy `.env.example` to `.env` and fill in the values below — it's the exhaustive reference, documenting every tunable with its default.

### Required

| Variable | Description |
|---|---|
| `DB_PASSWORD` | PostgreSQL password (any string you choose) |
| `SUPABASE_URL` | Supabase project URL — the identity provider. Access tokens are verified locally against its published JWKS |
| `SUPABASE_PUBLISHABLE_KEY` | Supabase publishable (anon) key. Served to the browser at runtime by `GET /config/auth` |
| `GOOGLE_API_KEY` | Google AI Studio key — every model defaults to the `google` provider |
| `EARTHDATA_USERNAME` / `EARTHDATA_PASSWORD` | NASA Earthdata credentials |
| `NOMINATIM_CONTACT_EMAIL` | The contact address in the Nominatim geocoder's User-Agent, so it must be a **real** email — Nominatim rejects placeholder `@example.com`/`.org`/`.net` addresses, and location lookups (ground *and* satellite) fail without it. Read from `AQS_API_EMAIL` when unset. EPA AQS data itself uses each user's own key, connected in Settings → Connectors; there is no shared EPA credential |
| `EARTHDATA_MCP_URL` / `EARTHDATA_MCP_TOKEN` | Endpoint and bearer token of the MCP stack (satellite path only) |

The backend refuses to boot without `DB_PASSWORD`, `SUPABASE_URL`, `SUPABASE_PUBLISHABLE_KEY`, and `GOOGLE_API_KEY`. Earthdata/MCP values aren't checked at boot but are required for the corresponding features to work.

### Worth knowing about

| Variable | Default | Description |
|---|---|---|
| Model provider/model | all `google` | Supervisor and exploration: `SUPERVISOR_MODEL_PROVIDER`/`LLM_MODEL` (default `gemini-3.7-flash`). A workflow's agent steps: `EARTHDATA_AGENT_PROVIDER`/`EARTHDATA_AGENT_MODEL` (default `gemini-3.5-flash-lite`). Set a provider to `groq` to route that model through Groq instead — then `GROQ_API_KEY` becomes required too — or to `portkey` to route it through the Portkey gateway, with a `@provider-slug/model` id as the model and `PORTKEY_API_KEY` required (see `.env.example`). |
| `RETRIEVAL_SOFT_CAP_BYTES` / `RETRIEVAL_HARD_CAP_BYTES` | 2 GiB / 10 GiB | A retrieval estimated at/below the soft cap proceeds automatically; above it (up to the hard cap) it pauses for in-chat confirmation; above the hard cap it's refused with guidance to narrow the request. |
| `LOG_LEVEL` / `LOG_FORMAT` | `INFO` / `text` | Set `LOG_FORMAT=json` for structured logs suitable for aggregators. |
| `CONNECTOR_ENCRYPTION_KEY` | — | Fernet key(s) encrypting per-user connector tokens (bring-your-own Earthdata token). Unset: the feature answers a structured 503 instead of blocking boot. |

---

## Features

- **Conversational querying** — ask in natural language; the supervisor routes to satellite or ground-sensor agents automatically.
- **Interactive maps** — MapLibre heatmap panels with light/dark basemaps and terrain, single- and multi-panel layouts, plus a time scrubber to step or animate through a multi-day map.
- **Compare mode** — put two regions, pollutants, or time windows side by side in a compare grid.
- **Data discovery** — search NASA collections by pollutant/region, preview a dataset's coverage and variables before plotting anything.
- **Variable guidance** — an inventory of a dataset's variables, related-variable suggestions (QA flags, companion bands), and a picker when a request is ambiguous.
- **Jobs panel** — long-running satellite retrievals surface as cancellable jobs you can watch to completion.
- **Trend plots, vertical profiles & statistics** — time-series charts, altitude/pressure profiles for layered products, and statistical summaries over a region and date range.
- **Provenance & export** — every chart carries its data provenance and methods; export as CSV, PNG, or NetCDF.
- **Persistent sessions** — full conversation history in PostgreSQL, one thread per session, revisitable from the sidebar.
- **Per-user connectors** — optionally link your own NASA Earthdata token instead of using the shared one in `.env`.
- **Degrade-don't-die** — the satellite path heals in the background when the MCP comes up; ground/EPA features never wait on it.
- **Observability** — structured JSON logging, `/health`, `/metrics`, and optional LangSmith tracing.

Beyond a set of built-in presets (OMI, TROPOMI, TEMPO NO₂/O₃/HCHO), the satellite path supports **any gridded NASA collection** — lat/lon are identified from CF metadata rather than a hard-coded list.

---

## Usage

The empty chat screen shows six starter prompts pulled live from the backend (`config/starter_prompts.py`) — each is tied to a benchmark case, so these are the questions most likely to work end-to-end:

```
What NASA datasets are available for NO2 column density over New Jersey?
Plot TROPOMI NO2 over New Jersey for 2024-01-15.
Show me how NO2 changed over Newark NJ during January 2024.
Compare TEMPO NO2 with EPA ground monitors over Newark NJ for the first week of January 2024.
Compare TEMPO NO2 over New Jersey between June 2025 and June 2026 — did it change?
What was the NO2 level in Newark, New Jersey yesterday?
```

A date/region with no granules in the source collection returns a refusal, not an error — that's by design. Prefer the starter chips, or a recent well-covered date, over guessing one from scratch.

Generated maps and plots appear inline and open in a lightbox on click. The left sidebar starts a new conversation or reopens a previous one — all history is persisted.

---

## Development

Run test suites through Docker so results match CI exactly — the image bakes in the native geospatial stack (PROJ, GEOS, GDAL) and CI-pinned dependencies. Host `python -m pytest` is discouraged for the same reason: those system libraries are only guaranteed to line up inside the image. **Always pass `--build`** — the test services bake source into the image at build time and won't see your edits otherwise.

```bash
docker compose --profile test run --build --rm backend-test    # pytest + coverage
docker compose --profile test run --build --rm frontend-test   # frontend tests
```

Run a subset while iterating:
```bash
docker compose --profile test run --build --rm backend-test sh -c "pytest tests/test_harness_supervisor.py -q"
```

**Python dependencies** are managed with [uv](https://docs.astral.sh/uv/). `Backend/pyproject.toml` declares them (runtime under `dependencies`, test and lint tools in the `dev` group) and `Backend/uv.lock` pins every package, direct and indirect, for every platform. The Docker image, CI and your editor's environment all install from that lock:

```bash
cd Backend && uv sync                        # create/refresh Backend/.venv from uv.lock
cd Backend && uv add 'somepkg>=1.2'         # add a runtime dependency (updates pyproject + lock)
cd Backend && uv add --dev 'sometool>=3'    # add a dev-only tool
cd Backend && uv lock --upgrade-package somepkg   # move one pin
```

Commit `uv.lock` with any `pyproject.toml` change: CI and the image build run `uv sync --locked`, which fails when the two disagree.

`.github/workflows/backend-ci.yml` runs on every push and PR to `main`: backend installs system geo deps, lints with `ruff`, audits every package in `uv.lock` with `pip-audit`, type-checks the package and the benchmark with `mypy`, runs the test suite against a Redis service with an 87% whole-package coverage gate, then builds the backend image and boots it until `/health` answers (`scripts/smoke-backend-image.sh`); frontend runs `npm ci`, `npm audit` (shipped dependencies), `npm run lint`, `npm test`, `npm run build`, a Docker image build, and a `docker compose config` validation of both compose files. The frontend image build is also the clean-checkout guard — it runs against exactly what a fresh clone contains, so anything that sneaks a gitignored file into the build fails there.

Postgres schema changes go in `sql/init_agent_charts.sql` / `sql/init_agent_artifacts.sql` — these only run against a fresh volume, so apply a local change with `docker compose down -v` then `docker compose up --build`. `sql/init_document_jobs.sql` holds the document job tables, which the app also creates when it starts, so change both; it can be run again on a database that has them.

---

## Deploying

**Images are published, not rebuilt on the target.** `.github/workflows/release.yml` builds both images and pushes them to `ghcr.io/<owner>/tta-backend` and `.../tta-frontend`. It runs on a `v*` tag (tagging the image with the version, `latest`, and an immutable `sha-<commit>`) or on demand from the Actions tab — deliberately *not* on every push to `main`, so a merge never depends on registry credentials. The workflow header explains how to add an `edge`-on-merge trigger once you've seen a publish succeed. A host runs a released build without a compiler:

```bash
IMAGE_TAG=v1.2.3 docker compose pull && IMAGE_TAG=v1.2.3 docker compose up -d
```

`IMAGE_REGISTRY` and `IMAGE_TAG` (see `.env.example`) select the coordinates; the defaults keep `docker compose up --build` building locally exactly as before. Pin an immutable tag anywhere it matters — a moving `latest` makes "which build is running?" unanswerable and rollback impossible.

**TLS is configuration, not image content.** Neither image contains a private key. Mount a keypair at `/etc/nginx/certs` as `tls.crt` + `tls.key` — the names a Kubernetes `kubernetes.io/tls` secret already projects, so the same image serves a real certificate without a rebuild. Locally that mount is `Frontend/certs`, filled by `scripts/setup-tls.sh`. If the mount is missing the frontend container stops immediately and prints what to do rather than failing inside OpenSSL.

**The backend publishes no host port.** nginx is the only way in, which is what makes its `limit_req` zones and the trusted-proxy `X-Forwarded-For` handling mean anything — a published `:8000` is a second door where neither applies. Reach the API at `https://<host>/api/...`. For local debugging that genuinely needs a direct port:

```bash
docker compose -f docker-compose.yml -f docker-compose.debug.yml up
```

That overlay binds `127.0.0.1:8000` only, and is opt-in per invocation so it cannot leak into a deployment. Note that traffic arriving that way skips nginx, so anything you measure through it — rate limiting, client-IP attribution — is measuring a path real requests never take.

**`/metrics` is not served at the edge.** The backend's `/metrics` is unauthenticated so a scraper on the compose network can reach it, and nginx returns 404 for `/api/metrics` so nothing outside the host can. Read it by hand with `docker compose exec backend curl -s localhost:8000/metrics`, or through the debug overlay.

These properties are pinned by `Backend/tests/test_deployment_contract.py`, which fails if the cert is baked back in, the port is republished, `/api/metrics` is reopened, an image loses its tag, or the external resources lose their provisioner.

---

## Operations

`/health` (dependency-aware readiness) and `/metrics` (Prometheus text format) are exposed by the backend — `/metrics` is intentionally exempt from API-key auth so a scraper can reach it, and nginx does not serve it. See [`docs/runbook.md`](docs/runbook.md) for response interpretation, key metrics, and diagnosing stalled requests or timeouts.

Prometheus, Grafana dashboards and Slack alerts run under the `observability` profile: `docker compose --profile observability up -d`, then http://127.0.0.1:3000. See [`observability/README.md`](observability/README.md).

---

## More docs

- [`docs/mcp-setup.md`](docs/mcp-setup.md) — joining the earthdata-retrieval MCP stack
- [`docs/runbook.md`](docs/runbook.md) — health checks, metrics, stalled requests, the cube cache
- [`observability/README.md`](observability/README.md) — Prometheus, Grafana dashboards and alerts
- [`docs/storage-architecture.md`](docs/storage-architecture.md) — every Postgres table and Docker volume, and why each exists
