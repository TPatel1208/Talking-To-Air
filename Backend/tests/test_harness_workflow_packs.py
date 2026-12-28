"""The shipped workflow specs under packs/: they load, run in the order and with the connectors stated here, and read only result fields their capabilities set."""
import unittest
from pathlib import Path

from tta_backend.domain.charts.colormaps import SEQUENTIAL_PALETTES
from tta_backend.datasets.registry import load_registry
from tta_backend.harness.capabilities.catalogue import build_registry
from tta_backend.harness.capabilities.result import CapabilityResult
from tta_backend.harness.workflows.expressions import Ref
from tta_backend.harness.workflows.inputs import AREA_CAPABILITY
from tta_backend.harness.workflows.loader import approved_parameter, load_packs
from tta_backend.harness.workflows.spec import UseStep, WorkflowSpec

PACKS = Path(__file__).resolve().parent.parent / "packs"
CAPABILITIES = build_registry()
DATASETS = load_registry()
CATALOGUE = load_packs(PACKS, CAPABILITIES, DATASETS)

# Step id order and connectors of each spec; a change to a procedure shows up here.
ORDERS: dict[str, tuple[str, ...]] = {
    "map": ("data", "figure"),
    "timeseries": ("data", "series", "figure", "average", "point", "point_figure", "point_average"),
    "vertical-profile": ("data", "profile", "figure"),
    "monitor-readings": (
        "find", "readings", "figure_series", "summary", "figure_map", "figure_table", "exceedances", "figure_exceedances",
    ),
    "smoke-map": ("extent", "figure"),
    "period-comparison": ("first_data", "second_data", "first_mean", "second_mean", "diff", "figure", "stat"),
    "satellite-vs-monitor": ("find", "data", "readings", "pair", "figure_series", "monitor_values", "figure_map"),
    "event-vs-baseline": (
        "event", "candidates", "available", "no_record", "too_few_available", "days", "checked", "too_few_confirmed",
        "baseline",
        "too_few_kept", "event_mean", "baseline_mean", "diff", "figure",
    ),
    "aqi-forecast": ("forecast", "figure"),
    "fire-map": ("fires", "figure"),
    "smoke-fire-map": ("extent", "fires", "figure"),
    "satellite-image": ("image",),
    "spc-upper-air-chart": ("chart",),
    "fires-vs-monitors": ("find", "readings", "exceedances", "fires", "matched", "figure_table", "figure_map"),
    "design-value-exclusion": ("chosen", "readings", "published", "values", "figure_values", "each_day", "figure_days"),
    "monitor-history": ("chosen", "readings", "season", "ranks", "figure_ranked", "figure_years", "figure_table"),
    "event-hours": (
        "chosen", "ozone", "particles", "neither", "figure_both", "figure_ozone", "figure_particles",
    ),
    "fire-ozone-evidence": (
        "find", "modelled", "readings", "exceedances", "matched", "figure_table", "fire_part", "figure_map",
    ),
    "upper-air-map": ("temperature", "height", "eastward", "northward", "ground", "fires", "figure", "fire_figure"),
}
CONNECTORS: dict[str, frozenset[str]] = {
    "map": frozenset({"earthdata"}),
    "timeseries": frozenset({"earthdata"}),
    "vertical-profile": frozenset({"earthdata"}),
    "monitor-readings": frozenset({"epa_aqs"}),
    "smoke-map": frozenset(),
    "period-comparison": frozenset({"earthdata"}),
    "satellite-vs-monitor": frozenset({"earthdata", "epa_aqs"}),
    "event-vs-baseline": frozenset({"earthdata"}),
    "aqi-forecast": frozenset(),
    "fire-map": frozenset({"firms"}),
    "smoke-fire-map": frozenset({"firms"}),
    "satellite-image": frozenset(),
    "spc-upper-air-chart": frozenset(),
    "fires-vs-monitors": frozenset({"firms", "epa_aqs"}),
    "design-value-exclusion": frozenset({"epa_aqs"}),
    "monitor-history": frozenset({"epa_aqs"}),
    "event-hours": frozenset({"epa_aqs"}),
    "fire-ozone-evidence": frozenset({"epa_aqs"}),
    "upper-air-map": frozenset({"firms"}),
}
# Connectors that differ in a later version, by (name, version).
VERSION_CONNECTORS: dict[tuple[str, int], frozenset[str]] = {
    ("monitor-readings", 4): frozenset({"epa_aqs", "airnow"}),
    ("monitor-readings", 5): frozenset({"epa_aqs", "airnow"}),
    ("monitor-readings", 6): frozenset({"epa_aqs", "airnow"}),
    ("monitor-readings", 7): frozenset({"epa_aqs", "airnow"}),
    # Fires are read only when an area for them is given.
    ("upper-air-map", 1): frozenset({"firms"}),
}

# What each capability a spec reads sets, read from the capability code. A name under
# summary, values or quality that is not listed here is not known to exist.
SCALARS = frozenset({"handle", "kind", "unit", "product"})
SECTIONS = ("summary", "values", "quality")
FIELDS: dict[str, dict[str, frozenset[str]]] = {
    "sources.satellite.get_data": {
        "summary": frozenset({"product", "area", "period", "parts"}),
        "values": frozenset({
            "area_name", "period_text", "rule", "qa_status", "date_role", "masking", "dropped_dates",
            "dropped_after_masking", "days_without_valid_data", "nearest_dates", "situation",
        }),
        "quality": frozenset({
            "valid_fraction", "valid_cells", "region_cells", "qa_status", "qa_pass_rate", "days_requested",
            "days_with_data", "missing_days", "missing_days_listed",
        }),
    },
    "sources.satellite.check_availability": {
        "values": frozenset({
            "area_name", "period_text", "available", "situation", "ruled_out", "granules", "days_with_data",
            "days_without_data",
        }),
    },
    "operations.select_comparison_days": {
        "values": frozenset({
            "days", "event_date", "day_type", "window_days", "limit", "latest", "selection", "situation",
        }),
    },
    "operations.check_comparison_days": {
        "values": frozenset({"days", "kept", "confirmed", "dropped", "event_date", "latest"}),
    },
    "sources.satellite.get_point_series": {
        "summary": frozenset({"points", "days_with_data", "first", "last"}),
        "values": frozenset({"area_name", "period_text", "rule", "situation"}),
    },
    "operations.aggregate_time": {
        "summary": frozenset({"stat", "time_steps", "time_steps_total", "mean", "min", "max", "max_location", "min_location", "cells"}),
        "values": frozenset({"basis"}),
    },
    "operations.regional_series": {
        "summary": frozenset({"stat", "points", "time_steps_total", "first", "last", "min", "max"}),
        "values": frozenset({"area_name", "weighting"}),
    },
    "operations.statistic": {
        "summary": frozenset({"value", "stat", "basis", "spread", "spread_basis", "count", "percentile"}),
    },
    "operations.difference": {
        "summary": frozenset({
            "change", "mean", "min", "max", "max_location", "min_location", "paired_cells", "cells_valid_in_either",
            "paired_fraction", "mean_difference", "percent_change", "percent_change_note", "withheld_cells",
            "area_exceeding_threshold", "products",
        }),
        "values": frozenset({"period_a", "period_b", "paired_percent"}),
    },
    "operations.pair_with_monitors": {
        "summary": frozenset({
            "monitors", "monitors_paired", "monitors_without_pairs", "paired_days", "pairs", "pooled_r", "per_monitor",
        }),
        "values": frozenset({"pairing", "ground_unit", "pollutant", "situation"}),
    },
    "operations.match_fire_days": {
        "summary": frozenset({
            "days_with_readings", "days_above_standard", "above_with_fires", "above_without_fires", "fires_not_above",
            "busiest_fires_not_above", "busiest_fire_day",
        }),
        "values": frozenset({"pollutant"}),
    },
    "operations.design_values": {
        "summary": frozenset({"monitors", "design_values", "critical_values", "without_days", "without_agreed_days", "brought_to_standard"}),
        "values": frozenset({"has_days"}),
    },
    "operations.season_days": {
        "summary": frozenset({"days", "season", "years"}),
        "values": frozenset({"label", "title"}),
    },
    "operations.day_ranks": {
        "summary": frozenset({"percentile_99", "season_days", "days_with_readings", "above_99th", "among_four_highest", "day_values"}),
        "values": frozenset({"p99"}),
    },
    "sources.monitors.choose": {
        "summary": frozenset({"monitors"}),
        "values": frozenset({"monitor_ids", "names", "start", "end", "monitor_names", "hourly_title"}),
    },
    "sources.monitors.site_days": {
        "summary": frozenset({"monitors", "values", "min", "max", "mean"}),
    },
    "sources.monitors.local_hours": {
        "summary": frozenset({"monitors", "hours", "peaks", "min", "max", "mean"}),
    },
    "operations.match_fire_ozone": {
        "summary": frozenset({
            "monitor_days_compared", "days_with_readings", "days_above_standard", "above_with_large_impact",
            "above_with_moderate_impact", "above_between_minimal_and_moderate", "above_with_minimal_impact",
            "above_not_modelled", "largest_fire_impact", "fire_part_by_day_above_standard",
            "model_too_low_above_standard", "event_flagged_above_standard", "mean_bias", "mean_bias_above_standard",
        }),
        "values": frozenset({"largest_impact_day", "map_title"}),
    },
    "operations.vertical_profile": {
        "summary": frozenset({"layers", "vertical_dim", "axes", "default_axis", "layer_order", "timesteps", "aggregation"}),
    },
    "sources.monitors.find": {
        "summary": frozenset({"monitors", "inside", "inside_found", "nearest_km", "farthest_km", "period"}),
        "values": frozenset({"monitor_ids"}),
    },
    "sources.monitors.readings": {
        "summary": frozenset({"monitors", "values", "min", "max", "mean", "period"}),
        "values": frozenset({"monitor_ids"}),
    },
    "sources.monitors.daily_summary": {
        "summary": frozenset({"rows", "monitors", "min", "max", "mean", "period"}),
        "values": frozenset({"standard", "value"}),
    },
    "sources.monitors.exceedance_days": {
        "summary": frozenset({"exceedance_days", "monitor_days_exceeding", "monitor_days_checked", "monitors", "max", "period"}),
        "values": frozenset({"standard", "level", "value", "days", "days_truncated", "highest_by_day"}),
    },
    "sources.monitors.choose_network": {
        "summary": frozenset({"named", "connected", "recent", "days", "monitors", "tail_start", "tail_days_with_readings"}),
        "values": frozenset({"network"}),
    },
    "sources.airnow.find": {
        "summary": frozenset({"monitors", "inside", "inside_found", "temporary", "nearest_km", "farthest_km"}),
        "values": frozenset({"monitor_ids", "files"}),
    },
    "sources.airnow.hourly": {
        "summary": frozenset({"monitors", "values", "min", "max", "mean", "period"}),
        "values": frozenset({"monitor_ids", "files"}),
    },
    "sources.airnow.daily": {
        "summary": frozenset({"monitors", "values", "min", "max", "mean", "period"}),
        "values": frozenset({"monitor_ids", "statistic", "files"}),
    },
    "sources.airnow.forecast": {
        "summary": frozenset({
            "areas", "rows", "dates", "nearest_km", "highest_aqi", "highest_aqi_category", "highest_aqi_date",
            "worst_category",
        }),
        "values": frozenset({"reporting_areas", "files"}),
    },
    "sources.fires.detections": {
        "summary": frozenset({
            "detections", "by_utc_day", "max_frp", "max_frp_utc_day", "first", "last", "by_confidence", "by_satellite", "clusters", "top_clusters",
        }),
        "values": frozenset({"sources", "area_name", "period_text", "unread_days"}),
        "quality": frozenset({"requests", "failed_requests", "skipped_rows"}),
    },
    "sources.ember.at_monitors": {
        "summary": frozenset({"places", "days", "max_fire_ozone", "days_large"}),
        "values": frozenset({"uncovered_days", "area_name", "period_text"}),
    },
    "sources.spc.upper_air_chart": {
        "summary": frozenset({"render_type", "title", "source_handles", "valid_time"}),
        "values": frozenset({"source_url", "valid_time", "period_text"}),
    },
    "sources.imagery.true_color": {
        "summary": frozenset({"render_type", "title", "source_handles", "satellite", "date"}),
        "values": frozenset({"source_url", "area_name", "period_text"}),
        "quality": frozenset({"missing_fraction"}),
    },
    "render.upper_air_map": {
        "values": frozenset({"valid_time", "highs", "lows", "greatest_height", "place_wind", "place_temperature", "overlay_points"}),
    },
    "sources.smoke.get_extent": {
        "summary": frozenset({"plumes", "by_density", "area_km2", "first_start", "last_end"}),
        "values": frozenset({"source_url", "sha256"}),
        "quality": frozenset({"repaired_records", "skipped_records"}),
    },
}
RESULT_FIELDS = frozenset(CapabilityResult.model_fields)

# Latest version of each workflow. Version 2 of the three below adds the optional cadence input.
LATEST: dict[str, int] = {name: 1 for name in ORDERS} | {
    "map": 4, "timeseries": 2, "period-comparison": 2, "monitor-readings": 7,
}
# Step orders that differ in a later version, by (name, version).
VERSION_ORDERS: dict[tuple[str, int], tuple[str, ...]] = {
    ("monitor-readings", 2): (
        "find", "readings", "figure_series", "reading_mean", "reading_max", "summary", "figure_map", "figure_table",
        "exceedances", "figure_exceedances",
    ),
    ("monitor-readings", 3): (
        "find", "readings", "figure_series", "reading_mean", "reading_max", "summary", "figure_map", "figure_table",
        "exceedances", "figure_exceedances",
    ),
    # Version 4 checks AQS for the last requested day, then runs the AQS steps or the AirNow ones.
    ("monitor-readings", 4): (
        "aqs_check",
        "find", "readings", "figure_series", "reading_mean", "reading_max", "summary", "figure_map", "figure_table",
        "exceedances", "figure_exceedances",
        "airnow_find", "airnow_daily", "airnow_daily_series", "airnow_daily_mean", "airnow_daily_max",
        "airnow_hourly", "airnow_hourly_series", "airnow_hourly_mean", "airnow_hourly_max",
        "airnow_no_view", "airnow_no_exceedances",
    ),
    # Version 3 can draw one map per day.
    ("map", 3): ("data", "figure", "daily_figure"),
    # Version 4 takes a palette and a colour range.
    ("map", 4): ("data", "figure", "daily_figure"),
    # Version 5 makes its table one row per monitor from the readings, on either network, and can draw one
    # monitor map per day.
    ("monitor-readings", 5): (
        "aqs_check",
        "find", "readings", "figure_series", "reading_mean", "reading_max", "summary", "figure_map",
        "figure_daily_maps", "monitor_table", "figure_table", "exceedances", "figure_exceedances",
        "airnow_find", "airnow_daily", "airnow_daily_series", "airnow_daily_mean", "airnow_daily_max",
        "airnow_daily_monitors", "airnow_daily_table",
        "airnow_hourly", "airnow_hourly_series", "airnow_hourly_mean", "airnow_hourly_max",
        "airnow_hourly_monitors", "airnow_hourly_table",
        "airnow_no_view", "airnow_no_exceedances",
    ),
}
# Versions 6 and 7 each add only a finding.
VERSION_ORDERS[("monitor-readings", 6)] = VERSION_ORDERS[("monitor-readings", 5)]
VERSION_ORDERS[("monitor-readings", 7)] = VERSION_ORDERS[("monitor-readings", 5)]
CADENCE_STEPS = {
    "map": ("data",),
    "timeseries": ("data", "point"),
    "period-comparison": ("first_data", "second_data"),
}


def unknown_path(capability: str, path: tuple[str, ...]) -> str | None:
    """Why a result path cannot be read from a capability's result, or None when it can."""
    known = FIELDS.get(capability, {})
    head = path[0]
    if head in SCALARS:
        return None if len(path) == 1 else f"{head} holds a single value"
    if head in SECTIONS:
        if len(path) == 1:
            return None
        if path[1] not in known.get(head, frozenset()):
            return f"{capability} is not known to set {head}.{path[1]}"
        return None
    if head in RESULT_FIELDS:
        return f"{head} is not read from a result"
    if head not in known.get("values", frozenset()):
        return f"{capability} is not known to set the value {head}"
    return None


def result_reads(spec: WorkflowSpec) -> list[tuple[str, str, tuple[str, ...]]]:
    """(where, capability, path) for every path read from a step's result, in steps and outputs."""
    found: list[tuple[str, str, tuple[str, ...]]] = []

    def capability_of(step_id: str) -> str:
        step = spec.step(step_id)
        assert isinstance(step, UseStep), f"{spec.name}: {step_id} is read as a result but is not a use step"
        return step.use

    def note(where: str, owner: str | None, ref: object) -> None:
        if not isinstance(ref, Ref) or not ref.path and ref.root != "own":
            return
        if ref.root == "step":
            found.append((where, capability_of(ref.name), ref.path))
        elif ref.root == "own":
            assert owner is not None
            found.append((where, capability_of(owner), (ref.name, *ref.path)))

    for step_id in spec.step_ids:
        for ref in spec.compiled(step_id).references():
            note(f"step {step_id}", step_id, ref)
    outputs = spec.compiled_outputs
    for finding in outputs.findings:
        for ref in finding.references():
            note(f"finding {finding.name}", None, ref)
    for entry in (*outputs.figures, *outputs.data):
        note("outputs", None, entry.ref)
    return found


class PackLoadTests(unittest.TestCase):
    def test_exactly_the_shipped_workflows_load(self):
        expected = [(name, version) for name in sorted(ORDERS) for version in range(1, LATEST[name] + 1)]
        self.assertEqual([(s.name, s.version) for s in CATALOGUE], expected)

    def test_each_is_a_runnable_draft(self):
        for spec in CATALOGUE:
            with self.subTest(spec.name):
                self.assertEqual(spec.status, "draft")
                self.assertTrue(spec.runnable, spec.not_runnable_reason)
                self.assertTrue(spec.examples)

    def test_the_index_has_one_line_per_workflow(self):
        lines = CATALOGUE.index().splitlines()
        self.assertEqual(len(lines), len(ORDERS))
        for line, name in zip(lines, sorted(ORDERS), strict=True):
            self.assertTrue(line.startswith(f"{name} v{LATEST[name]} (draft): "), line)

    def test_every_capability_used_may_be_run_again(self):
        """A document job runs a step again after a crash, which only a retry_safe capability allows."""
        used = {step.use for spec in CATALOGUE for step in map(spec.step, spec.step_ids) if isinstance(step, UseStep)}
        self.assertTrue(used)
        self.assertEqual([name for name in sorted(used | {AREA_CAPABILITY}) if not CAPABILITIES.get(name).retry_safe], [])

    def test_step_order(self):
        for name, order in ORDERS.items():
            for version in range(1, LATEST[name] + 1):
                with self.subTest(f"{name} v{version}"):
                    self.assertEqual(CATALOGUE.get(name, version).order(), VERSION_ORDERS.get((name, version), order))

    def test_connectors(self):
        for name, connectors in CONNECTORS.items():
            for version in range(1, LATEST[name] + 1):
                with self.subTest(f"{name} v{version}"):
                    expected = VERSION_CONNECTORS.get((name, version), connectors)
                    self.assertEqual(CATALOGUE.get(name, version).connectors(CAPABILITIES), expected)

    def test_a_run_needs_beforehand_only_the_connectors_of_steps_sure_to_run(self):
        for spec in CATALOGUE:
            if (spec.name, spec.version) in VERSION_CONNECTORS:
                continue
            with self.subTest(f"{spec.name} v{spec.version}"):
                self.assertEqual(spec.required_connectors(CAPABILITIES), CONNECTORS[spec.name])
        upper_air = CATALOGUE.get("upper-air-map", 1)
        self.assertEqual(upper_air.required_connectors(CAPABILITIES), frozenset())
        self.assertEqual(upper_air.required_connectors(CAPABILITIES, {"fires_in": "Kansas"}), frozenset())
        v4 = CATALOGUE.get("monitor-readings", 4)
        cases = {
            # The network rule decides at run time, so nothing is needed beforehand.
            (): frozenset(),
            (("pollutant", "no2"),): frozenset(),
            (("network", "aqs"),): frozenset({"epa_aqs"}),
            (("network", "airnow"),): frozenset(),
            (("network", "airnow"), ("pollutant", "no2")): frozenset({"airnow"}),
            (("network", "airnow"), ("pollutant", "so2")): frozenset({"airnow"}),
        }
        for given, needed in cases.items():
            with self.subTest(given):
                self.assertEqual(v4.required_connectors(CAPABILITIES, dict(given)), needed)

    def test_specs_leave_approved_to_the_runner(self):
        for spec in CATALOGUE:
            for step in spec.steps:
                if isinstance(step, UseStep):
                    self.assertNotIn("approved", step.with_, f"{spec.name} {step.id}")


class CadenceTests(unittest.TestCase):
    def test_version_one_is_unchanged_and_takes_no_cadence(self):
        for name in CADENCE_STEPS:
            spec = CATALOGUE.get(name, 1)
            with self.subTest(name):
                self.assertNotIn("cadence", spec.inputs)
                for step_id in CADENCE_STEPS[name]:
                    self.assertNotIn("cadence", spec.step(step_id).with_)

    def test_version_two_takes_an_optional_cadence_choice(self):
        for name in CADENCE_STEPS:
            with self.subTest(name):
                self.assertEqual(CATALOGUE.versions(name)[:2], (1, 2))
                declared = CATALOGUE.get(name, 2).inputs["cadence"]
                self.assertEqual(declared.type, "choice")
                self.assertEqual(tuple(declared.options or ()), ("hourly", "daily", "monthly"))
                self.assertTrue(declared.optional)
                self.assertTrue(declared.nullable)

    def test_map_version_three_keeps_the_cadence_and_adds_daily_maps_and_a_title(self):
        spec = CATALOGUE.get("map", 3)
        self.assertEqual(spec.inputs["cadence"].options, CATALOGUE.get("map", 2).inputs["cadence"].options)
        self.assertEqual((tuple(spec.inputs["maps"].options or ()), spec.inputs["maps"].default), (("period", "daily"), "period"))
        self.assertTrue(spec.inputs["title"].nullable)
        self.assertEqual((spec.step("figure").when, spec.step("daily_figure").when), ('maps == "period"', 'maps == "daily"'))
        self.assertEqual(spec.step("daily_figure").with_["by_day"], True)

    def test_map_version_four_passes_the_palette_and_range_to_both_figures(self):
        spec = CATALOGUE.get("map", 4)
        self.assertEqual(tuple(spec.inputs["palette"].options or ()), SEQUENTIAL_PALETTES)
        for name in ("palette", "vmin", "vmax"):
            self.assertTrue(spec.inputs[name].nullable)
            for step in ("figure", "daily_figure"):
                self.assertEqual(spec.step(step).with_[name], f"${name}")

    def test_version_two_passes_the_cadence_to_every_retrieval(self):
        for name, step_ids in CADENCE_STEPS.items():
            spec = CATALOGUE.get(name, 2)
            retrievals = [
                s.id for s in spec.steps
                if isinstance(s, UseStep) and s.use in ("sources.satellite.get_data", "sources.satellite.get_point_series")
            ]
            with self.subTest(name):
                self.assertEqual(tuple(retrievals), step_ids)
                for step_id in retrievals:
                    self.assertEqual(spec.step(step_id).with_["cadence"], "$cadence")

    def test_vertical_profile_is_left_alone(self):
        self.assertNotIn("cadence", CATALOGUE.get("vertical-profile", 1).inputs)


class ProductTests(unittest.TestCase):
    def approved(self, name: str, step: str) -> object:
        return approved_parameter(CATALOGUE.get(name, 1), step, CAPABILITIES)

    def test_map_leaves_the_choice_to_the_registry(self):
        self.assertEqual(self.approved("map", "data"), "registry_default")

    def test_profile_is_limited_to_the_layered_product(self):
        self.assertEqual(self.approved("vertical-profile", "data"), ["TEMPO_O3PROF"])

    def test_both_periods_share_one_approved_list_and_one_product(self):
        first = self.approved("period-comparison", "first_data")
        self.assertIsInstance(first, list)
        self.assertEqual(first, self.approved("period-comparison", "second_data"))
        spec = CATALOGUE.get("period-comparison", 1)
        self.assertEqual(spec.dependencies("second_data"), {"first_data"})

    def test_the_monitor_comparison_is_limited_to_the_no2_products_and_asks_for_daily_values(self):
        self.assertEqual(self.approved("satellite-vs-monitor", "data"), ["TEMPO_NO2", "TROPOMI_NO2", "OMI_NO2"])
        self.assertEqual(CATALOGUE.get("satellite-vs-monitor", 1).step("data").with_["cadence"], "daily")

    def test_comparison_takes_the_second_period_minus_the_first(self):
        spec = CATALOGUE.get("period-comparison", 1)
        with_ = {key: (node.name if isinstance(node, Ref) else None) for key, node in spec.compiled("diff").with_.items}
        self.assertEqual((with_["a"], with_["b"]), ("first_mean", "second_mean"))

    def test_each_satellite_workflow_takes_an_optional_named_product(self):
        for name in ("map", "timeseries", "vertical-profile", "period-comparison", "satellite-vs-monitor"):
            declared = CATALOGUE.get(name, 1).inputs["named"]
            self.assertEqual(declared.type, "text", name)
            self.assertTrue(declared.optional, name)

    def test_listed_products_measure_a_quantity(self):
        for spec in CATALOGUE:
            if isinstance(spec.products, dict):
                for listed in spec.products.values():
                    if isinstance(listed, tuple):
                        for key in listed:
                            self.assertIsNotNone(DATASETS[key].quantity, key)


class NetworkRuleTests(unittest.TestCase):
    """monitor-readings v4: the conditions that choose EPA AQS or AirNow."""

    spec = CATALOGUE.get("monitor-readings", 4)

    def when(self, step_id: str) -> str | None:
        return self.spec.step(step_id).when

    def test_the_user_may_name_the_network_and_auto_is_the_default(self):
        declared = self.spec.inputs["network"]
        self.assertEqual(tuple(declared.options or ()), ("auto", "aqs", "airnow"))
        self.assertEqual(declared.default, "auto")

    def test_the_check_always_runs_and_is_told_the_named_network(self):
        check = self.spec.step("aqs_check")
        self.assertEqual(check.use, "sources.monitors.choose_network")
        self.assertIsNone(self.when("aqs_check"))
        self.assertEqual((check.with_["network"], check.with_["start"], check.with_["end"]),
                         ("$network", "$dates.start", "$dates.end"))

    def test_each_network_runs_when_named_or_chosen(self):
        self.assertEqual(self.when("find"), 'network == "aqs" or $aqs_check.network == "aqs"')
        self.assertEqual(self.when("airnow_find"), 'network == "airnow" or $aqs_check.network == "airnow"')
        # Every later step reads one network's find, so it is skipped with it and a run never mixes them.
        for step_id in self.spec.step_ids:
            if step_id in ("aqs_check", "find", "airnow_find"):
                continue
            behind = self.read_through(step_id)
            with self.subTest(step_id):
                self.assertEqual(len(behind & {"find", "airnow_find"}), 1, behind)
                self.assertEqual("airnow_find" in behind, step_id.startswith("airnow_"))

    def read_through(self, step_id: str) -> set[str]:
        """The steps whose being skipped skips this one, directly or through others."""
        found: set[str] = set()
        pending = [step_id]
        while pending:
            for dep in self.spec.reads(pending.pop()):
                if dep not in found:
                    found.add(dep)
                    pending.append(dep)
        return found

    def test_airnow_reads_daily_values_except_for_no2_and_so2_which_are_hourly(self):
        self.assertEqual(self.when("airnow_daily"), 'pollutant != "no2" and pollutant != "so2"')
        self.assertEqual(self.when("airnow_hourly"), 'pollutant == "no2" or pollutant == "so2"')

    def test_the_views_airnow_cannot_build_are_stated_gaps(self):
        for step_id in ("airnow_no_view", "airnow_no_exceedances"):
            step = self.spec.step(step_id)
            self.assertEqual(step.kind, "stop", step_id)
            self.assertFalse(step.required, step_id)

    def test_both_networks_report_the_reading_level_under_one_name(self):
        sources: dict[str, set[str]] = {}
        for finding in self.spec.compiled_outputs.findings:
            ref = finding.value
            assert isinstance(ref, Ref)
            sources.setdefault(finding.name, set()).add(ref.name)
        self.assertEqual(sources["reading_mean"], {"reading_mean", "airnow_daily_mean", "airnow_hourly_mean"})
        self.assertEqual(sources["reading_max"], {"reading_max", "airnow_daily_max", "airnow_hourly_max"})
        self.assertEqual(sources["monitors_found"], {"find", "airnow_find"})


class ResultPathTests(unittest.TestCase):
    """The loader does not check the path after $step, so each is checked here against FIELDS."""

    def test_every_path_read_from_a_result_is_known(self):
        total = 0
        for spec in CATALOGUE:
            for where, capability, path in result_reads(spec):
                total += 1
                with self.subTest(f"{spec.name}: {where}: {capability} {'.'.join(path)}"):
                    self.assertIsNone(unknown_path(capability, path))
        self.assertGreater(total, 20)

    def test_input_paths_are_the_parts_of_a_date_range(self):
        for spec in CATALOGUE:
            for step_id in spec.step_ids:
                for ref in spec.compiled(step_id).references():
                    if isinstance(ref, Ref) and ref.root == "input" and ref.path:
                        with self.subTest(f"{spec.name}: {step_id}: {ref.text()}"):
                            self.assertEqual(spec.inputs[ref.name].type, "date_range")
                            self.assertIn(ref.path, {("start",), ("end",)})

    def test_the_guard_rejects_a_path_nothing_sets(self):
        get_data = "sources.satellite.get_data"
        self.assertIsNone(unknown_path(get_data, ("quality", "valid_fraction")))
        self.assertIsNone(unknown_path(get_data, ("summary",)))
        self.assertIsNone(unknown_path(get_data, ("product",)))
        self.assertIsNotNone(unknown_path(get_data, ("summary", "mean")))
        self.assertIsNotNone(unknown_path(get_data, ("product", "name")))
        self.assertIsNotNone(unknown_path(get_data, ("situation_text",)))
        self.assertIsNotNone(unknown_path("render.map", ("summary", "title")))
        self.assertIsNone(unknown_path("sources.monitors.exceedance_days", ("level",)))


if __name__ == "__main__":
    unittest.main()
