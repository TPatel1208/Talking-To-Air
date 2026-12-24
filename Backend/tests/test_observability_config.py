"""The Prometheus rules and Grafana dashboards agree with the backend.

These files are only read by Prometheus and Grafana, so a metric renamed in
the backend, or a failure category added to the harness, would otherwise
leave a panel or an alert silently empty. The files resolve through the same
``../..`` path as test_deployment_contract.py; inside the test container the
compose file mounts ./observability at /observability.
"""
from __future__ import annotations

import json
import os
import re
import unittest
from typing import Any

import yaml
from prometheus_client import REGISTRY

from benchmark.pricing import PRICES_PER_MILLION
import tta_backend.infrastructure.metrics  # noqa: F401  (registers every backend metric)
from tta_backend.harness.trace import FailureCategory

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.normpath(os.path.join(_HERE, "..", "..", "observability"))

FAILURE_CLASSES = "capability_class:harness_step_failures:rate5m"
# Data source uids, as provisioned in grafana/provisioning/datasources.
PROMETHEUS, LOKI, TRACE = "prometheus", "loki", "harness-trace"
# Prometheus's own series, present for every scrape target.
PROMETHEUS_SERIES = {"up"}
_KEYWORDS = {"by", "without", "on", "ignoring", "group_left", "group_right", "bool", "and", "or", "unless", "offset"}


def _path(*parts: str) -> str:
    path = os.path.join(_ROOT, *parts)
    assert os.path.exists(path), (
        f"{path} not found. Inside the test container this means backend-test "
        "no longer mounts ./observability."
    )
    return path


def _yaml(*parts: str) -> Any:
    with open(_path(*parts), encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _rules(name: str) -> list[dict[str, Any]]:
    return [rule for group in _yaml("prometheus", "rules", name)["groups"] for rule in group["rules"]]


def _dashboards() -> dict[str, dict[str, Any]]:
    folder = _path("grafana", "dashboards")
    boards = {}
    for name in sorted(os.listdir(folder)):
        if name.endswith(".json"):
            with open(os.path.join(folder, name), encoding="utf-8") as handle:
                boards[name] = json.load(handle)
    return boards


def _panels(board: dict[str, Any], source: str | None = None) -> list[dict[str, Any]]:
    """The board's panels, rows left out, optionally only those on ``source``."""
    return [
        panel for panel in board["panels"]
        if panel["type"] != "row" and (source is None or panel["datasource"]["uid"] == source)
    ]


def _categories(expr: str) -> set[str]:
    match = re.search(r'failure_category=~"([^"]+)"', expr)
    assert match is not None, f"no failure_category matcher in {expr!r}"
    return set(match.group(1).split("|"))


def metric_names(expr: str) -> set[str]:
    """The series names a PromQL expression reads."""
    expr = re.sub(r'"(?:[^"\\]|\\.)*"', '""', expr)
    expr = re.sub(r"\{[^}]*\}", "", expr)
    expr = re.sub(r"\[[^\]]*\]", "", expr)
    expr = re.sub(r"\b(?:by|without|on|ignoring|group_left|group_right)\s*\([^)]*\)", "", expr)
    names = set()
    for match in re.finditer(r"[A-Za-z_:][A-Za-z0-9_:]*", expr):
        if match.group() in _KEYWORDS or expr[match.end():].lstrip().startswith("("):
            continue
        names.add(match.group())
    return names


def exporter_series() -> set[str]:
    """The series cAdvisor and the Postgres and Redis exporters expose, captured
    from the pinned images."""
    with open(_path("prometheus", "tests", "exporter-series.txt"), encoding="utf-8") as handle:
        return {line.strip() for line in handle if line.strip() and not line.startswith("#")}


def exported_series() -> set[str]:
    """Every series name the backend's registry can expose, observed or not."""
    suffixes = {"counter": ("_total", "_created"), "histogram": ("_bucket", "_count", "_sum", "_created"),
                "summary": ("_count", "_sum", "_created")}
    names: set[str] = set()
    for family in REGISTRY.collect():
        names.add(family.name)
        names.update(family.name + suffix for suffix in suffixes.get(family.type, ()))
    return names


class MetricNameExtractionTests(unittest.TestCase):
    def test_functions_labels_ranges_and_grouping_are_not_metric_names(self) -> None:
        expr = ('histogram_quantile(0.95, sum by (capability, le) '
                '(rate(harness_step_duration_seconds_bucket{kind="use", capability=~"$capability"}[$__rate_interval])))'
                ' / on (capability) recorded:name:rate5m * 60')
        self.assertEqual(metric_names(expr), {"harness_step_duration_seconds_bucket", "recorded:name:rate5m"})


class FailureClassTests(unittest.TestCase):
    def test_every_failure_category_is_in_exactly_one_class(self) -> None:
        by_class = {
            rule["labels"]["class"]: _categories(rule["expr"])
            for rule in _rules("recording.yml") if rule.get("record") == FAILURE_CLASSES
        }
        listed = [category for categories in by_class.values() for category in categories]
        duplicated = sorted({c for c in listed if listed.count(c) > 1})
        self.assertEqual(duplicated, [], f"categories in more than one class: {duplicated}")
        self.assertEqual(
            set(listed), {category.value for category in FailureCategory},
            "recording.yml's failure classes and FailureCategory differ; a new category "
            "must be given a class so it does not silently count as success.",
        )

    def test_the_paging_alert_uses_the_system_error_class(self) -> None:
        [system] = [
            _categories(rule["expr"]) for rule in _rules("recording.yml")
            if rule.get("record") == FAILURE_CLASSES and rule["labels"]["class"] == "system_error"
        ]
        [alert] = [rule for rule in _rules("alerts.yml") if rule.get("alert") == "CapabilitySystemErrors"]
        for line in alert["expr"].splitlines():
            if "failure_category=~" in line:
                with self.subTest(line=line.strip()):
                    self.assertEqual(_categories(line), system)


class SeriesExistTests(unittest.TestCase):
    """A panel or rule naming a series the backend never exports draws nothing."""

    def setUp(self) -> None:
        recorded = {rule["record"] for rule in _rules("recording.yml") if "record" in rule}
        self.known = exported_series() | exporter_series() | recorded | PROMETHEUS_SERIES

    def test_rules_read_only_known_series(self) -> None:
        for name in ("recording.yml", "alerts.yml"):
            for rule in _rules(name):
                with self.subTest(rule=rule.get("record") or rule.get("alert")):
                    self.assertEqual(metric_names(rule["expr"]) - self.known, set())

    def test_dashboards_read_only_known_series(self) -> None:
        for file, board in _dashboards().items():
            for panel in _panels(board, PROMETHEUS):
                for target in panel["targets"]:
                    with self.subTest(dashboard=file, panel=panel["title"], ref=target["refId"]):
                        self.assertEqual(metric_names(target["expr"]) - self.known, set())
            for variable in board["templating"]["list"]:
                if variable.get("datasource", {}).get("uid") != PROMETHEUS:
                    continue
                with self.subTest(dashboard=file, variable=variable["name"]):
                    match = re.match(r"label_values\(([A-Za-z_:][A-Za-z0-9_:]*)", variable["definition"])
                    self.assertIsNotNone(match)
                    assert match is not None
                    self.assertIn(match.group(1), self.known)


def alloy_labels() -> set[str]:
    """The stream labels Alloy puts on every log line, plus the one Loki adds."""
    with open(_path("alloy", "config.alloy"), encoding="utf-8") as handle:
        config = handle.read()
    labels = set(re.findall(r'target_label\s*=\s*"(\w+)"', config))
    for block in re.findall(r"stage\.labels\s*\{\s*values\s*=\s*\{([^}]*)\}", config):
        labels.update(re.findall(r"(\w+)\s*=", block))
    return labels | {"service_name"}


def stream_labels(logql: str) -> set[str]:
    """Label names in a LogQL expression's stream selectors."""
    names = set()
    for selector in re.findall(r"\{([^}]*)\}", logql):
        names.update(re.findall(r"(\w+)\s*(?:=~|!~|!=|=)", selector))
    return names


class LogQueryTests(unittest.TestCase):
    """A log panel filtering on a label Alloy never sets shows nothing."""

    def test_alloy_sets_the_labels_the_dashboards_rely_on(self) -> None:
        self.assertLessEqual({"container", "service", "level"}, alloy_labels())

    def test_log_panels_select_only_labels_alloy_sets(self) -> None:
        known = alloy_labels()
        for file, board in _dashboards().items():
            for panel in _panels(board, LOKI):
                for target in panel["targets"]:
                    with self.subTest(dashboard=file, panel=panel["title"], ref=target["refId"]):
                        self.assertEqual(stream_labels(target["expr"]) - known, set())
            for variable in board["templating"]["list"]:
                if variable.get("datasource", {}).get("uid") != LOKI:
                    continue
                with self.subTest(dashboard=file, variable=variable["name"]):
                    match = re.match(r"label_values\((\w+)\)", variable["definition"])
                    self.assertIsNotNone(match)
                    assert match is not None
                    self.assertIn(match.group(1), known)


class DashboardTests(unittest.TestCase):
    def test_every_panel_uses_a_provisioned_data_source(self) -> None:
        sources = {
            source["uid"]: source["type"]
            for source in _yaml("grafana", "provisioning", "datasources", "datasources.yml")["datasources"]
        }
        self.assertEqual(set(sources), {PROMETHEUS, LOKI, TRACE})
        for file, board in _dashboards().items():
            for panel in _panels(board):
                with self.subTest(dashboard=file, panel=panel["title"]):
                    uid = panel["datasource"]["uid"]
                    self.assertIn(uid, sources)
                    self.assertEqual(panel["datasource"]["type"], sources[uid])
                    for target in panel["targets"]:
                        self.assertEqual(target["datasource"]["uid"], uid)

    def test_the_trace_source_signs_in_as_the_read_only_role(self) -> None:
        [trace] = [s for s in _yaml("grafana", "provisioning", "datasources", "datasources.yml")["datasources"]
                   if s["uid"] == TRACE]
        self.assertEqual(trace["user"], "grafana_reader")
        self.assertEqual(trace["secureJsonData"]["password"], "${GRAFANA_DB_PASSWORD}")

    def test_dashboards_have_unique_uids_and_fit_the_grid(self) -> None:
        boards = _dashboards()
        self.assertEqual(
            sorted(boards),
            ["backend-overview.json", "harness.json", "infrastructure.json", "llm-cost.json", "logs.json"],
        )
        uids = [board["uid"] for board in boards.values()]
        self.assertEqual(len(uids), len(set(uids)))
        for file, board in boards.items():
            ids = [panel["id"] for panel in board["panels"]]
            self.assertEqual(len(ids), len(set(ids)), f"{file} repeats a panel id")
            for panel in board["panels"]:
                with self.subTest(dashboard=file, panel=panel["title"]):
                    pos = panel["gridPos"]
                    self.assertLessEqual(pos["x"] + pos["w"], 24)

    def test_the_cost_panels_use_the_benchmarks_prices(self) -> None:
        priced = [
            target["rawSql"] for panel in _dashboards()["llm-cost.json"]["panels"] for target in panel.get("targets", [])
            if "WITH prices" in target.get("rawSql", "")
        ]
        self.assertEqual(len(priced), 3)
        expected = [
            (name, price.input, price.output, price.cache_read, price.cache_creation)
            for name, price in PRICES_PER_MILLION
        ]
        for query in priced:
            rows = re.findall(r"\((\d+), '([^']+)', ([\d.]+), ([\d.]+), ([\d.]+), ([\d.]+)\)", query)
            self.assertEqual([(name, *map(float, prices)) for _, name, *prices in rows], expected)
            self.assertEqual([int(rank) for rank, *_ in rows], list(range(1, len(rows) + 1)))

    def test_the_exporter_fixture_covers_each_exporter(self) -> None:
        names = exporter_series()
        for prefix in ("container_", "machine_", "pg_", "redis_"):
            with self.subTest(prefix=prefix):
                self.assertTrue(any(name.startswith(prefix) for name in names))

    def test_backend_down_holds_back_only_the_backends_own_warnings(self) -> None:
        """Database, Redis, container and exporter warnings may be the cause of
        the outage, so BackendDown must not hide them."""
        alerts = {rule["alert"]: rule for rule in _rules("alerts.yml") if "alert" in rule}
        [inhibit] = _yaml("alertmanager", "alertmanager.yml")["inhibit_rules"]
        self.assertEqual(inhibit["source_matchers"], ['alertname="BackendDown"'])
        [target] = inhibit["target_matchers"]
        match = re.fullmatch(r'alertname=~"([^"]+)"', target)
        self.assertIsNotNone(match, "inhibit by alert name, not by severity")
        assert match is not None
        for name in match.group(1).split("|"):
            with self.subTest(alert=name):
                self.assertIn(name, alerts)
                self.assertNotRegex(alerts[name]["expr"], r"\b(pg_|redis_|container_|up\{job=~)")

    def test_the_role_script_keeps_the_password_out_of_the_log(self) -> None:
        with open(_path("postgres", "grafana-reader.sql"), encoding="utf-8") as handle:
            script = handle.read()
        password_at = script.index("PASSWORD :'reader_password'")
        for setting in ("SET log_statement = 'none';", "SET log_min_error_statement = panic;",
                        "SET log_min_duration_statement = -1;"):
            with self.subTest(setting=setting):
                self.assertIn(setting, script)
                self.assertLess(script.index(setting), password_at)

    def test_the_provider_loads_the_folder_compose_mounts(self) -> None:
        [provider] = _yaml("grafana", "provisioning", "dashboards", "dashboards.yml")["providers"]
        self.assertEqual(provider["options"]["path"], "/etc/grafana/dashboards")


if __name__ == "__main__":
    unittest.main()
