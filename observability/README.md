# Observability

Prometheus scrapes the backend's `/metrics`, Grafana shows it, and Alertmanager sends alerts to Slack. All three run under the `observability` compose profile, so a plain `docker compose up` does not start them.

## Start it

1. Set `GRAFANA_ADMIN_PASSWORD` in `.env`. Grafana refuses to start without it.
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
| `prometheus/prometheus.yml` | Scrape jobs (backend, Prometheus, Alertmanager) and the rule files |
| `prometheus/rules/recording.yml` | Precomputed success and error ratios, latency percentiles, the prompt-cache hit rate |
| `prometheus/rules/alerts.yml` | Alert rules |
| `prometheus/tests/rules.test.yml` | `promtool` unit tests for the rules |
| `alertmanager/alertmanager.yml` | Routing and the Slack receiver |
| `grafana/provisioning/` | The Prometheus data source and the dashboard loader |
| `grafana/dashboards/` | Backend overview, Harness, LLM cost |

Prometheus keeps 15 days in the `prometheus_data` volume, or less once it reaches `PROMETHEUS_RETENTION_SIZE` (5 GB by default). The `grafana_data` volume holds only Grafana's own database; dashboards and the data source are reloaded from this folder.

## Dashboards

| Dashboard | Question it answers |
| --- | --- |
| Backend overview | Is the app up and healthy? Requests, 5xx, `/chat` turn time, admission control, retrieval and stores. |
| Harness | Are the tools working, and how fast? Success and system error rate per capability, failure mix, tool latency, run outcomes, MCP calls, pipeline phases. |
| LLM cost | What do turns cost, and is the prompt cache working? Tokens by model and role, cache-read share, tokens per run, model latency. |

The JSON files are the source of truth, and Grafana will not save a change to them. To change a dashboard:

1. Edit it in Grafana.
2. Open **Edit → Settings → JSON Model** and copy the JSON.
3. Replace the file in `grafana/dashboards/` and commit it.
4. Run `docker compose --profile observability restart grafana`, or wait for Grafana to reload it.

`Backend/tests/test_observability_config.py` fails when a panel or rule reads a series the backend does not export, so a renamed metric shows up in CI rather than as an empty panel.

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

While `BackendDown` fires, the warnings are held back. The thresholds are starting values. An alert on the prompt-cache hit rate is planned once a week of real data shows what normal looks like.

`increase()` cannot see the first sample of a new series, so a failure category seen for the first time counts from its second occurrence.

**Slack.** Create an incoming webhook for the alerts channel and put its URL in `.env` as `SLACK_WEBHOOK_URL`, then run `docker compose --profile observability up -d alertmanager`. Until it is set, alerts still fire and show in Prometheus, and Alertmanager logs each delivery it could not make.

## Checking a change

The rules and configs are checked in CI with the images `docker-compose.yml` pins. To run the same checks locally:

```bash
docker run --rm -v "$PWD/observability/prometheus:/etc/prometheus:ro" --entrypoint promtool prom/prometheus:v3.16.0 check config /etc/prometheus/prometheus.yml
docker run --rm -v "$PWD/observability/prometheus:/etc/prometheus:ro" -w /etc/prometheus/tests --entrypoint promtool prom/prometheus:v3.16.0 test rules rules.test.yml
docker run --rm -v "$PWD/observability/alertmanager:/etc/alertmanager:ro" --entrypoint amtool prom/alertmanager:v0.35.1 check-config /etc/alertmanager/alertmanager.yml
```

## Changing the Grafana password

`GRAFANA_ADMIN_PASSWORD` is applied only when `grafana_data` is first created. To change it later:

```bash
docker compose --profile observability exec grafana grafana cli admin reset-admin-password '<new password>'
```

Then update `.env` to match.
