# Observability

Prometheus scrapes the backend's `/metrics` and three exporters, Alloy ships every container's logs to Loki, Grafana shows all of it plus the harness trace tables, and Alertmanager sends alerts to Slack. The exporters are cAdvisor (memory, CPU and OOM kills per container), the Postgres exporter and the Redis exporter. Everything here runs under the `observability` compose profile, so a plain `docker compose up` does not start it.

## Start it

1. Set `GRAFANA_ADMIN_PASSWORD` and `GRAFANA_DB_PASSWORD` in `.env`. Grafana refuses to start without either. The second is for `grafana_reader`, the read-only Postgres role Grafana uses for the harness trace tables; any new value works, since the stack creates the role.
2. Optionally set `SLACK_WEBHOOK_URL` (see [Alerts](#alerts)).
3. Start the stack with the profile:

   ```bash
   docker compose --profile observability up -d
   ```

4. Open Grafana at http://127.0.0.1:3000 and sign in as `admin`. The dashboards are in the **Talking to Air** folder.

Only Grafana publishes a port, on loopback. For Prometheus's own UI (raw queries, rule state, targets), add the debug overlay, which maps it to http://127.0.0.1:9090:

```bash
docker compose -f docker-compose.yml -f docker-compose.debug.yml --profile observability up -d
```

On a remote host, reach Grafana through an SSH tunnel: `ssh -L 3000:127.0.0.1:3000 <host>`.

## What is here

| Path | What it holds |
| --- | --- |
| `prometheus/prometheus.yml` | Scrape jobs (backend, Prometheus, Alertmanager, cAdvisor, Postgres, Redis, Loki, Alloy) and the rule files |
| `prometheus/rules/recording.yml` | Precomputed success and error ratios, latency percentiles, the prompt-cache hit rate |
| `prometheus/rules/alerts.yml` | Alert rules |
| `prometheus/tests/rules.test.yml` | `promtool` unit tests for the rules |
| `prometheus/tests/exporter-series.txt` | Every series name the pinned exporters expose, for the config tests |
| `alertmanager/alertmanager.yml` | Routing and the Slack receiver |
| `loki/loki.yml` | Log storage, kept 15 days |
| `alloy/config.alloy` | Which containers' logs to read, the labels they get, and the lines dropped |
| `postgres/grafana-reader.sql` | Creates or updates the `grafana_reader` role |
| `postgres/grafana-grants.sql` | The columns `grafana_reader` may read |
| `grafana/provisioning/` | The Prometheus, Loki and harness trace data sources, and the dashboard loader |
| `grafana/dashboards/` | Backend overview, Harness, LLM cost, Infrastructure, Logs |

Prometheus keeps only the cAdvisor series the dashboards and alerts read, for containers named `tta-*` other than the test suites' `tta-test-*` databases; cAdvisor itself exports thousands. Alloy leaves the `tta-test-*` logs out too.

Prometheus keeps 15 days in the `prometheus_data` volume, or less once it reaches `PROMETHEUS_RETENTION_SIZE` (5 GB by default). Loki keeps 15 days of logs in `loki_data`, and `alloy_data` records how far each container's log has been read. The `grafana_data` volume holds only Grafana's own database; dashboards and data sources are reloaded from this folder.

## Dashboards

| Dashboard | Question it answers |
| --- | --- |
| Backend overview | Is the app up and healthy? Requests, 5xx, run duration, admission control, retrieval and stores. |
| Harness | Are the tools working, and how fast? Success and system error rate per capability, failure mix, tool latency, run outcomes, MCP calls, pipeline phases, and tables of recent failed steps and runs from the trace. |
| LLM cost | Where do tokens go? Totals for the selected range (14 days by default) and tokens by feature, step and model from the `llm_usage` table, with a cost estimated from list prices (keep the prices in its queries the same as `Backend/benchmark/pricing.py`; a test checks); live token rates, cache-read share, tokens per run and model latency from Prometheus. |
| Infrastructure | Are the containers, Postgres and Redis healthy? Memory against each container's limit, CPU, OOM kills, Postgres connections, size and transactions, Redis memory against maxmemory, clients and keys. |
| Logs | What are the containers saying? Lines and errors per container, and the lines themselves, filtered by container, level and a search. |

## Logs

Alloy reads the logs of every container named `tta-*` and labels each line with `container`, `service`, `stream` (stdout or stderr) and `level`. Prometheus's scrapes and the health checks are dropped, since they log a line every few seconds. The level comes from the backend's JSON field (`LOG_FORMAT=json`) or from the text formats of uvicorn, Postgres and nginx, in upper case; a line it cannot read is `UNKNOWN`, and Postgres's ordinary messages are `LOG`. Other JSON fields are not labels, so filter on them in a query instead: `{container="tta-backend"} | json | event="startup_complete"`.

## Harness trace in Grafana

The Harness dashboard's Recent failures tables read `harness_runs` and `harness_trace_entries` directly, and the LLM cost dashboard reads `llm_usage`, as `grafana_reader`. That role can read run ids, modes, statuses, step kinds, capabilities, failure categories, reasons and timings, and every column of `llm_usage` but its id. It cannot read `user_id`, `conversation_id`, a step's `params` or `result`, or any other table, and every session it opens is read-only. `grafana-db-reader` applies `postgres/grafana-reader.sql` each time the stack starts, so a changed `GRAFANA_DB_PASSWORD` takes effect on the next `up`. It waits only for the database, then up to two minutes for the backend to create the trace and usage tables; if they are still missing it sets the role and leaves the grants for the next `up`. The script switches off statement logging for its session, so the password never reaches the Postgres log or Loki. Grafana itself waits for neither the backend nor the database, so the dashboards come up during an outage. `Backend/tests/test_observability_postgres.py` runs the grants and every dashboard query against real tables.

The JSON files are the source of truth, and Grafana will not save a change to them. To change a dashboard:

1. Edit it in Grafana.
2. Open **Edit → Settings → JSON Model** and copy the JSON.
3. Replace the file in `grafana/dashboards/` and commit it.
4. Run `docker compose --profile observability restart grafana`, or wait for Grafana to reload it.

`Backend/tests/test_observability_config.py` fails when a panel or rule reads a series that neither the backend nor an exporter exposes, so a renamed metric shows up in CI rather than as an empty panel.

## What counts as a failure

Each harness failure category belongs to one class in `recording.yml`. Only the `system_error` class pages.

| Class | Categories |
| --- | --- |
| `system_error` | `internal_error`, `model_failure`, `source_down`, `source_unavailable` |
| `capacity` | `input_evicted`, `budget_exhausted` |
| `product_gap` | `unsupported_shape` |
| `caller` | `bad_input`, `credential_invalid` |
| `expected` | `no_data`, `request_too_large` |
| `excluded` | `cancelled`, left out of every rate |

A new `FailureCategory` fails `test_observability_config.py` until it is given a class.

## Alerts

| Alert | Fires when | Severity |
| --- | --- | --- |
| `BackendDown` | The backend misses scrapes for 2 minutes | Critical |
| `CapabilitySystemErrors` | One capability has at least 3 system errors in 30 minutes, and they are over 20% of its steps | Critical |
| `ServerErrors` | At least 5 responses with a 5xx status in 15 minutes | Warning |
| `AdmissionShedding` | Admission control refused any request in 15 minutes | Warning |
| `RetrievalTimeouts` | At least 2 retrieval timeouts in 30 minutes | Warning |
| `McpUnavailable` | At least 3 MCP calls failed to connect or timed out in 10 minutes | Warning |
| `ContainerOomKilled` | A container was killed for running out of memory in the last 15 minutes | Critical |
| `PostgresDown` | The Postgres exporter cannot reach the database for 2 minutes | Critical |
| `RedisDown` | The Redis exporter cannot reach Redis for 2 minutes | Critical |
| `ContainerMemoryNearLimit` | A container uses over 90% of its memory limit for 5 minutes | Warning |
| `PostgresConnectionsHigh` | Connections are over 80% of `max_connections` for 10 minutes | Warning |
| `RedisMemoryNearMax` | Redis uses over 80% of `maxmemory` for 5 minutes; at the limit it refuses writes | Warning |
| `ExporterDown` | cAdvisor, the Postgres or Redis exporter, Loki or Alloy misses scrapes for 5 minutes | Warning |

While `BackendDown` fires, the warnings read from the backend's own metrics (`ServerErrors`, `AdmissionShedding`, `RetrievalTimeouts`, `McpUnavailable`) are held back. Database, Redis, container and exporter warnings still go out, since they may be the cause. The thresholds are starting values. An alert on the prompt-cache hit rate is planned once a week of real data shows what normal looks like.

`increase()` cannot see the first sample of a new series, so a failure category seen for the first time counts from its second occurrence.

`ContainerMemoryNearLimit` covers only containers with a `mem_limit`; `db` has none, so its memory shows on the Infrastructure dashboard without an alert. `ContainerOomKilled` can miss a container killed and restarted between two scrapes; for the backend, `BackendDown` still fires if it does not come back.

**Slack.** Create an incoming webhook for the alerts channel and put its URL in `.env` as `SLACK_WEBHOOK_URL`, then run `docker compose --profile observability up -d alertmanager`. Until it is set, alerts still fire and show in Prometheus, and Alertmanager logs each delivery it could not make.

## Checking a change

The rules and configs are checked in CI with the images `docker-compose.yml` pins. To run the same checks locally:

```bash
docker run --rm -v "$PWD/observability/prometheus:/etc/prometheus:ro" --entrypoint promtool prom/prometheus:v3.16.0 check config /etc/prometheus/prometheus.yml
docker run --rm -v "$PWD/observability/prometheus:/etc/prometheus:ro" -w /etc/prometheus/tests --entrypoint promtool prom/prometheus:v3.16.0 test rules rules.test.yml
docker run --rm -v "$PWD/observability/alertmanager:/etc/alertmanager:ro" --entrypoint amtool prom/alertmanager:v0.35.1 check-config /etc/alertmanager/alertmanager.yml
```

After changing an exporter's image tag, regenerate `prometheus/tests/exporter-series.txt` with the stack running, keeping its three comment lines at the top:

```bash
for t in cadvisor:8080 postgres-exporter:9187 redis-exporter:9121; do docker exec tta-prometheus wget -qO- "http://$t/metrics"; done \
  | grep -v '^#' | sed -E 's/[{ ].*//' | grep -E '^(container_|machine_|pg_|redis_)' | sort -u
```

## What the exporters can see

- **cAdvisor** runs unprivileged and mounts the host's `/`, `/sys` and `/var/lib/docker` read-only, plus exactly two sockets: Docker's and containerd's. `:ro` does not limit a socket, and either one is as good as root on the host, so cAdvisor publishes no port and only Prometheus talks to it. A read-only Docker API proxy cannot take their place here: with Docker Desktop's containerd image store, cAdvisor reads containerd directly, and older releases that use only the Docker API cannot find the containers. If root-equivalent access is unacceptable on a host, Telegraf's Docker input through a read-only socket proxy reports the same memory and restart data without mounting either socket. Both sockets, and socket-proxy's, are mounted with `create_host_path: false`: where a socket is missing, compose refuses to start the service ("bind source path does not exist") rather than creating an empty directory that would leave cAdvisor without container names.
- **The Postgres exporter** connects as `postgres` with `DB_PASSWORD`, the same user the backend uses, and reads only statistics views.
- **The Redis exporter** reads `INFO` and key counts from the live Redis.
- **socket-proxy** is the only other service that mounts the Docker socket. It passes Alloy GET requests for container lists, container details, logs and network lists, and refuses every other method and endpoint, so nothing reached through it can change the host. Container details include environment variables, so Alloy can read the backend's secrets; it publishes no port.
- **Loki** stores every container's log lines for 15 days and publishes no port; read them through Grafana.

## Changing the Grafana password

`GRAFANA_ADMIN_PASSWORD` is applied only when `grafana_data` is first created. To change it later:

```bash
docker compose --profile observability exec grafana grafana cli admin reset-admin-password '<new password>'
```

Then update `.env` to match.
