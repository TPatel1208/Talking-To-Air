"""operations.ratio: values worked by hand, pairing, hiding, refusals, classes, disclosures, and how its map and document read."""
import tracemalloc
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from tests.test_harness_operations import MASKING, NOW, OperationsCase
from tta_backend.datasets.registry import load_registry
from tta_backend.documents import print_figures
from tta_backend.documents.captions import lineage, quantity_text
from tta_backend.documents.methods import Uses, document_methods, reader_text
from tta_backend.domain.analysis.ratio import pair_times, ratio_of_means
from tta_backend.domain.analysis.reduction import reduce_over_time
from tta_backend.harness.capabilities import invoke
from tta_backend.harness.capabilities.operations import compare, reduce
from tta_backend.harness.capabilities.operations.ratio import MIN_CELLS, RATIO_PAIRS, THRESHOLDS, ratio
from tta_backend.harness.capabilities.render.maps import render_map
from tta_backend.harness.handles import Descriptor
from tta_backend.harness.handles.model import Period
from tta_backend.harness.knowledge import load_notes
from tta_backend.harness.specialists.prompt import notes_in_play
from tta_backend.harness.trace import FailureCategory
from tta_backend.services.payload_figures import _heatmap

PACKS = Path(__file__).resolve().parent.parent / "packs"
LATS = [40.0, 40.02, 40.04]
LONS = [-75.0, -74.98, -74.96, -74.94]
CELLS = (len(LATS), len(LONS))
UNIT = "molecules/cm^2"
# 18:30 UTC at 75 W is 13:30 local solar time.
JUNE = [f"2024-06-{day:02d}T18:30" for day in range(1, 21)]
PERIOD = ("2024-06-01", "2024-06-20")


def columns(steps: list[float] | np.ndarray, times: list[str] | None, *, name: str, unit: str = UNIT, lats: Any = LATS, lons: Any = LONS) -> xr.Dataset:
    """Every cell of a step holding that step's value (in 1e15), or an array of (time, lat, lon) values."""
    values = np.asarray(steps, dtype=float) * 1e15
    shape = (len(lats), len(lons))
    if times is None:
        return xr.Dataset({name: (("lat", "lon"), np.broadcast_to(values, shape).copy(), {"units": unit})}, coords={"lat": lats, "lon": lons})
    if values.ndim == 1:
        values = np.broadcast_to(values[:, None, None], (len(times), *shape)).copy()
    return xr.Dataset(
        {name: (("time", "lat", "lon"), values, {"units": unit})},
        coords={"time": pd.to_datetime(times).values, "lat": lats, "lon": lons},
    )


def ones(steps: int) -> np.ndarray:
    return np.ones((steps, *CELLS))


class RatioCase(OperationsCase):
    async def hcho(self, steps: Any, times: list[str] | None = JUNE, **kwargs: Any) -> str:
        return await self.column("vertical_column", "hcho_total_column", "TEMPO_HCHO", steps, times, **kwargs)

    async def no2(self, steps: Any, times: list[str] | None = JUNE, **kwargs: Any) -> str:
        return await self.column("vertical_column_troposphere", "no2_tropospheric_column", "TEMPO_NO2", steps, times, **kwargs)

    async def column(
        self, name: str, quantity: str, product: str, steps: Any, times: list[str] | None, *,
        period: tuple[str, str] = PERIOD, **grid: Any,
    ) -> str:
        return await self.grid(
            columns(steps, times, name=name, **grid), quantity=quantity, unit=grid.get("unit", UNIT), product=product,
            period=period, masking={**MASKING, "variable": name},
        )

    async def run_ratio(self, a: str, b: str, **params: Any) -> Any:
        return await invoke(self.env, ratio, {"numerator": a, "denominator": b, **params})

    async def values(self, result: Any) -> np.ndarray:
        return np.asarray((await self.opened(result.handle))["hcho_no2_ratio"].values)


class ValueTests(RatioCase):
    async def test_the_means_are_divided_not_the_steps(self):
        # Means 10 and 4 give 2.5; the mean of the ratios 4/2 and 16/6 would be 2.33.
        a, b = await self.hcho([4.0, 16.0] * 10), await self.no2([2.0, 6.0] * 10)
        result = await self.run_ratio(a, b)

        np.testing.assert_allclose(await self.values(result), 2.5)
        self.assertEqual((result.status, result.kind, result.unit, result.product), ("done", "grid", None, None))
        s = result.summary
        self.assertEqual((s["paired_time_steps"], s["paired_days"], s["median_days_per_cell"]), (20, 20, 20.0))
        self.assertEqual((s["cells"], s["paired_cells"], s["paired_fraction"]), (12, 12, 1.0))
        self.assertAlmostEqual(s["mean_of_cells"], 2.5)
        self.assertAlmostEqual(s["median"], 2.5)
        self.assertNotIn("classes", s)
        self.assertEqual(
            result.method,
            "The HCHO and NO2 columns were paired over 20 scans and averaged where both had valid data, and the mean HCHO "
            "was divided by the mean NO2 in 12 cells; cells with a mean NO2 under 1.5 × 10¹⁵ molecules/cm² or a mean HCHO "
            "that is not positive were left out.",
        )
        record = await self.record(result.handle)
        self.assertEqual(record.parents, (a, b))
        self.assertEqual((record.descriptor.quantity, record.descriptor.unit), ("hcho_no2_ratio", None))
        self.assertEqual(record.descriptor.period, Period(start=PERIOD[0], end=PERIOD[1]))
        self.assertEqual(record.parameters["products"], ["TEMPO_HCHO", "TEMPO_NO2"])
        self.assertEqual([m["variable"] for m in record.descriptor.masking["inputs"]], ["vertical_column", "vertical_column_troposphere"])
        self.assert_bounded(result)

    async def test_the_distribution_is_over_cells(self):
        top = ones(20) * np.arange(1.0, 13.0).reshape(CELLS) * 2
        s = (await self.run_ratio(await self.hcho(top), await self.no2([2.0] * 20))).summary
        self.assertAlmostEqual(s["median"], 6.5)
        self.assertAlmostEqual(s["percentile_25"], 3.75)
        self.assertAlmostEqual(s["percentile_75"], 9.25)
        self.assertEqual((s["min"], s["max"]), (1.0, 12.0))

    async def test_a_value_missing_on_one_side_is_left_out_of_both_means(self):
        top, bottom = ones(20) * 8.0, ones(20) * 4.0
        # Step 0's NO2 is ten times higher where HCHO was lost to cloud, so it must not reach the NO2 mean.
        top[0, 0, 0], bottom[0, 0, 0] = np.nan, 40.0
        result = await self.run_ratio(await self.hcho(top), await self.no2(bottom))
        np.testing.assert_allclose(await self.values(result), 2.0)
        self.assertEqual(result.summary["paired_fraction"], round(239 / 240, 3))

    async def test_only_scans_both_have_are_used_and_near_equal_starts_are_one_scan(self):
        times = [f"2024-06-{day:02d}T18:30:20" for day in range(3, 23)]
        a = await self.hcho([90.0, 90.0] + [8.0] * 18)
        b = await self.no2([4.0] * 18 + [90.0, 90.0], times, period=("2024-06-03", "2024-06-22"))
        result = await self.run_ratio(a, b)
        np.testing.assert_allclose(await self.values(result), 2.0)
        self.assertEqual(result.summary["paired_time_steps"], 18)
        self.assertEqual((await self.record(result.handle)).descriptor.period, Period(start="2024-06-03", end="2024-06-20"))
        self.assertTrue(any("The inputs cover different dates" in d for d in result.disclosures))

    def test_a_neighbouring_scan_is_never_paired(self):
        a = columns([1.0, 1.0], ["2024-06-01T18:00", "2024-06-01T18:40"], name="a")["a"]
        b = columns([1.0, 1.0], ["2024-06-01T18:05", "2024-06-01T18:40"], name="b")["b"]
        pairs = pair_times(a, b)
        self.assertEqual((pairs.numerator, pairs.denominator), ([1], [1]))

    def test_an_evening_scan_after_midnight_utc_belongs_to_its_local_day(self):
        a = columns([1.0], ["2024-06-02T00:30"], name="a")["a"]
        pairs = pair_times(a, a)
        self.assertEqual(pairs.days, ["2024-06-01"])
        self.assertAlmostEqual(pairs.hours[0], 19.5, delta=0.05)

    async def test_midday_keeps_early_afternoon_scans(self):
        times = [t for day in range(1, 21) for t in (f"2024-06-{day:02d}T14:00", f"2024-06-{day:02d}T18:30")]
        a, b = await self.hcho([40.0, 8.0] * 20, times), await self.no2([4.0] * 40, times)
        midday = await self.run_ratio(a, b, hours="midday")
        np.testing.assert_allclose(await self.values(midday), 2.0)
        self.assertEqual(midday.summary["paired_time_steps"], 20)
        self.assertFalse(any("local solar time" in d for d in midday.disclosures))
        self.assertIn("paired over 20 scans between 11:30 and 15:30 local solar time and averaged", midday.method)
        whole = await self.run_ratio(a, b)
        np.testing.assert_allclose(await self.values(whole), 6.0)
        self.assertTrue(any("20 of 40 scans fall outside" in d for d in whole.disclosures))
        self.assertNotIn("local solar time", whole.method)


class StreamingTests(unittest.TestCase):
    """Reading one scan at a time gives what reducing the whole cube gives."""

    def cubes(self, steps: int = 60) -> tuple[xr.DataArray, xr.DataArray]:
        # Unevenly many scans an hour, out of time order, with gaps.
        rng = np.random.default_rng(3)
        minutes = rng.permutation(np.cumsum(rng.integers(7, 70, steps)))
        times = [str(pd.Timestamp("2024-06-01") + pd.Timedelta(minutes=int(m))) for m in minutes]
        cubes = []
        for mean in (10.0, 4.0):
            values = rng.normal(mean, 1.0, (steps, *CELLS))
            values[rng.random(values.shape) < 0.4] = np.nan
            cubes.append(columns(values, times, name="x")["x"].astype("float32"))
        return cubes[0], cubes[1]

    def test_the_weighting_is_that_of_reduce_over_time(self):
        a, b = self.cubes()
        both = np.isfinite(a) & np.isfinite(b)
        found = {}
        for cadence in ("hourly", "daily", "monthly", "unknown"):
            out = ratio_of_means(a, b, pairs=pair_times(a, b), cadence=cadence, floor=1e15)
            expected = reduce_over_time(a.where(both), "mean", cadence)[0] / reduce_over_time(b.where(both), "mean", cadence)[0]
            np.testing.assert_allclose(out["field"].values, expected.transpose("lat", "lon").values, rtol=1e-5)
            self.assertAlmostEqual(out["paired_fraction"], float(both.sum() / (np.isfinite(a) | np.isfinite(b)).sum()))
            found[cadence] = out["field"].values
        # The scans are uneven enough for the weighting to show.
        self.assertGreater(np.abs(found["hourly"] - found["unknown"]).max(), 1e-3)

    def test_the_days_of_a_typical_cell(self):
        a, b = self.cubes()
        both = np.isfinite(a) & np.isfinite(b)
        pairs = pair_times(a, b)
        held = pd.DataFrame(both.values.reshape(len(pairs.days), -1)).groupby(pairs.days).any().sum()
        out = ratio_of_means(a, b, pairs=pairs, cadence="hourly", floor=1e15)
        self.assertEqual(out["median_days"], float(held.median()))

    def test_the_memory_used_does_not_grow_with_the_scans(self):
        lats, lons = 40 + np.arange(60) * 0.02, -75 + np.arange(60) * 0.02
        times = [str(pd.Timestamp("2024-06-01") + pd.Timedelta(hours=h)) for h in range(240)]
        a = columns([8.0] * 240, times, name="a", lats=lats, lons=lons)["a"].astype("float32")
        b = columns([4.0] * 240, times, name="b", lats=lats, lons=lons)["b"].astype("float32")
        pairs = pair_times(a, b)
        tracemalloc.start()
        self.addCleanup(tracemalloc.stop)
        ratio_of_means(a, b, pairs=pairs, cadence="hourly", floor=1e15)
        self.assertLess(tracemalloc.get_traced_memory()[1], a.nbytes / 2)


class HiddenTests(RatioCase):
    async def test_low_no2_and_hcho_that_is_not_positive_are_hidden_and_counted_once(self):
        top, bottom = ones(20) * 8.0, ones(20) * 4.0
        bottom[:, 0, 0] = 1.4
        top[:, 0, 1] = -1.0
        with self.subTest("ten cells survive"):
            result = await self.run_ratio(await self.hcho(top), await self.no2(bottom))
            field = await self.values(result)
            self.assertTrue(np.isnan(field[0, 0]) and np.isnan(field[0, 1]))
            self.assertEqual(np.isfinite(field).sum(), 10)
            self.assertEqual((result.summary["hidden_low_no2"], result.summary["hidden_hcho_not_positive"]), (1, 1))
            self.assertTrue(any(d.startswith("17% of the paired cells are hidden: 1 with") for d in result.disclosures))
        with self.subTest("counted once"):
            top[:, 0, 0] = -1.0
            result = await self.run_ratio(await self.hcho(top), await self.no2(bottom))
            self.assertEqual((result.summary["hidden_low_no2"], result.summary["hidden_hcho_not_positive"]), (1, 1))

    async def test_a_noisy_negative_step_stays_in_the_mean(self):
        result = await self.run_ratio(await self.hcho([-4.0, 20.0] * 10), await self.no2([4.0] * 20))
        np.testing.assert_allclose(await self.values(result), 2.0)

    async def test_the_floor_is_a_parameter(self):
        a, b = await self.hcho([8.0] * 20), await self.no2([4.0] * 20)
        result = await self.run_ratio(a, b, min_no2=5e15)
        self.assertEqual((result.status, result.values["situation"]), ("insufficient_evidence", "too_few_cells"))
        self.assertIn(f"0 of 12 paired cells can be divided and at least {MIN_CELLS} are needed", result.reason)
        self.assertIn("5 × 10¹⁵", result.reason)

    async def test_no_shared_scan_or_value_is_insufficient(self):
        a = await self.hcho([8.0] * 20)
        shifted = [t.replace("18:30", "18:50") for t in JUNE]
        result = await self.run_ratio(a, await self.no2([4.0] * 20, shifted))
        self.assertEqual(result.values["situation"], "no_shared_scans")
        result = await self.run_ratio(a, await self.no2([np.nan] * 20))
        self.assertEqual(result.status, "insufficient_evidence")
        self.assertEqual(await self.run_status_midday_without_afternoon(), "no_shared_scans")

    async def run_status_midday_without_afternoon(self) -> str:
        morning = [t.replace("18:30", "13:30") for t in JUNE]
        result = await self.run_ratio(await self.hcho([8.0] * 20, morning), await self.no2([4.0] * 20, morning), hours="midday")
        return str(result.values["situation"])


class RefusalTests(RatioCase):
    async def reason(self, a: str, b: str, **params: Any) -> tuple[str, str]:
        failure = await self.refusal(ratio, {"numerator": a, "denominator": b, **params})
        return failure.result["refusal"], str(failure)

    async def test_only_hcho_over_no2_is_divided(self):
        a, b = await self.hcho([8.0] * 20), await self.no2([4.0] * 20)
        reason, text = await self.reason(b, a)
        self.assertEqual(reason, "unsupported_pair")
        self.assertIn("no2_tropospheric_column over hcho_total_column is not a supported ratio", text)
        self.assertEqual(list(RATIO_PAIRS), [("hcho_total_column", "no2_tropospheric_column")])

    async def test_two_instruments_are_refused(self):
        omi = await self.column("no2", "no2_tropospheric_column", "OMI_NO2", [4.0] * 20, JUNE)
        reason, text = await self.reason(await self.hcho([8.0] * 20), omi)
        self.assertEqual(reason, "instrument_mismatch")
        self.assertIn("TEMPO and OMI/Aura", text)

    async def test_omi_is_refused_for_its_grids_before_its_unit_spelling(self):
        a = await self.column("column_amount", "hcho_total_column", "OMI_HCHO", [8.0], ["2024-06-01"],
                              lats=np.arange(40.05, 41, 0.1), lons=np.arange(-74.95, -74, 0.1))
        b = await self.column("ColumnAmountNO2TropCloudScreened", "no2_tropospheric_column", "OMI_NO2", [4.0], ["2024-06-01"],
                              unit="molec/cm2", lats=np.arange(40.125, 41, 0.25), lons=np.arange(-74.875, -74, 0.25))
        reason, text = await self.reason(a, b)
        self.assertEqual(reason, "grid_mismatch")
        self.assertIn("0.1 by 0.1 degree", text)

    async def test_units(self):
        a = await self.hcho([8.0] * 20)
        self.assertEqual((await self.reason(a, await self.no2([4.0] * 20, unit="mol/m^2")))[0], "unit_mismatch")
        both = await self.hcho([8.0] * 20, unit="mol/m^2"), await self.no2([4.0] * 20, unit="mol/m^2")
        self.assertEqual((await self.reason(*both))[0], "wrong_unit")

    async def test_periods(self):
        july = [t.replace("-06-", "-07-") for t in JUNE]
        a = await self.hcho([8.0] * 20)
        later = await self.no2([4.0] * 20, july, period=("2024-07-01", "2024-07-20"))
        self.assertEqual((await self.reason(a, later))[0], "disjoint_periods")
        flat_a, flat_b = await self.hcho(8.0, None), await self.no2(4.0, None, period=("2024-06-05", "2024-06-20"))
        self.assertEqual((await self.reason(flat_a, flat_b))[0], "periods_differ")
        self.assertEqual((await self.reason(a, await self.no2(4.0, None)))[0], "one_time_axis")
        self.assertEqual((await self.reason(flat_a, await self.no2(4.0, None), hours="midday"))[0], "no_hours")

    async def test_a_maximum_over_time_is_refused_and_a_mean_is_accepted_with_a_disclosure(self):
        a, b = await self.hcho([4.0, 16.0] * 10), await self.no2([2.0, 6.0] * 10)
        peak = await invoke(self.env, reduce.aggregate_time, {"data": a, "stat": "max"})
        mean_a = await invoke(self.env, reduce.aggregate_time, {"data": a})
        mean_b = await invoke(self.env, reduce.aggregate_time, {"data": b})
        self.assertEqual((await self.reason(peak.handle, mean_b.handle))[0], "not_a_mean")
        result = await self.run_ratio(mean_a.handle, mean_b.handle)
        np.testing.assert_allclose(await self.values(result), 2.5)
        [note] = [d for d in result.disclosures if "not paired scan by scan" in d]
        self.assertIn("number of days with data is unknown and may be far fewer than the period", note)
        self.assertFalse(any("at most" in d for d in result.disclosures))
        self.assertIsNone(result.summary["paired_time_steps"])


class DisclosureTests(RatioCase):
    async def test_a_long_warm_early_afternoon_average_says_only_what_the_ratio_is(self):
        result = await self.run_ratio(await self.hcho([8.0] * 20), await self.no2([4.0] * 20))
        self.assertEqual(len(result.disclosures), 1)
        self.assertIn("not a surface measurement and not a regulatory determination", result.disclosures[0])

    async def test_few_days_months_and_hours(self):
        times = ["2024-04-30T14:00", "2024-04-30T18:30"]
        period = ("2024-04-30", "2024-04-30")
        result = await self.run_ratio(await self.hcho([8.0] * 2, times, period=period), await self.no2([4.0] * 2, times, period=period))
        text = " ".join(result.disclosures)
        self.assertIn("Half of the cells have data on 1 day or fewer, and this ratio needs at least 14", text)
        self.assertIn("The data includes April.", text)
        self.assertIn("1 of 2 scans fall outside 11:30 to 15:30 local solar time", text)

    async def test_averages_over_a_short_period_span_at_most_its_days(self):
        period = ("2024-04-28", "2024-05-02")
        result = await self.run_ratio(await self.hcho(8.0, None, period=period), await self.no2(4.0, None, period=period))
        text = " ".join(result.disclosures)
        self.assertIn("The averages span at most 5 days, and this ratio needs at least 14", text)
        self.assertIn("number of days with data is unknown", text)
        self.assertIn("The period includes April.", text)

    async def test_the_days_behind_a_typical_cell_count_not_the_days_in_the_period(self):
        top = ones(20) * 8.0
        top[5:, :, :] = np.nan
        top[5:, 0, 0] = 8.0
        result = await self.run_ratio(await self.hcho(top), await self.no2([4.0] * 20))
        self.assertEqual((result.summary["paired_days"], result.summary["median_days_per_cell"]), (20, 5.0))
        self.assertTrue(any("on 5 days or fewer" in d for d in result.disclosures))

    async def test_two_product_versions_are_named(self):
        nrt = await self.column("vertical_column_troposphere", "no2_tropospheric_column", "TEMPO_NO2_NRT", [4.0] * 20, JUNE)
        result = await self.run_ratio(await self.hcho([8.0] * 20), nrt)
        self.assertTrue(any("version V04 and the NO2 version V02" in d for d in result.disclosures))


class ClassTests(RatioCase):
    async def test_area_shares_and_the_source(self):
        top = ones(20) * 4.0
        top[:, 0], top[:, 1], top[:, 2] = 3.0 * 4, 3.2 * 4, 4.2 * 4
        a, b = await self.hcho(top), await self.no2([4.0] * 20)
        result = await self.run_ratio(a, b, thresholds="jin2020_us")
        weights = np.cos(np.deg2rad(LATS))
        c = result.summary["classes"]
        shares = [c["voc_limited_share"], c["transitional_share"], c["nox_limited_share"]]
        np.testing.assert_allclose(shares, weights / weights.sum(), atol=5e-4)
        note = result.disclosures[-1]
        for phrase in ("draft method", "Jin et al. 2020", "3.2 to 4.1", "set with OMI data", "applied here to TEMPO", "vary by city",
                       "not of the whole area", "low NO2 are left out, and those are often rural"):
            self.assertIn(phrase, note)
        self.assert_bounded(result)

    async def test_each_set_can_be_named_and_an_unknown_one_is_invalid(self):
        a, b = await self.hcho([8.0] * 20), await self.no2([4.0] * 20)
        regimes = {}
        for name, chosen in THRESHOLDS.items():
            c = (await self.run_ratio(a, b, thresholds=name)).summary["classes"]
            self.assertEqual((c["transitional_from"], c["transitional_to"]), (chosen.low, chosen.high))
            regimes[name] = c["voc_limited_share"]
        # 2.0 is under every Jin range and on the edge of the older one, which counts as transitional.
        self.assertEqual(regimes, {"jin2020_us": 1.0, "jin2020_los_angeles": 1.0, "jin2020_houston": 1.0, "duncan2010": 0.0})
        failure = await self.refusal(ratio, {"numerator": a, "denominator": b, "thresholds": "denver"})
        self.assertIs(failure.category, FailureCategory.BAD_INPUT)


class PresentationTests(RatioCase):
    async def drawn(self, **params: Any) -> dict[str, Any]:
        top = ones(20) * np.linspace(4.0, 20.0, 12).reshape(CELLS)
        result = await self.run_ratio(await self.hcho(top), await self.no2([4.0] * 20))
        shown = await invoke(self.env, render_map, {"grid": result.handle, **params})
        self.assertEqual(shown.status, "done")
        return dict(self.env.context.artifacts.stored[shown.charts[0]])

    async def test_the_map_names_the_ratio_has_no_unit_and_credits_both_products(self):
        payload = await self.drawn()
        self.assertEqual((payload["title"], payload["units"]), ("HCHO/NO2 ratio over New Jersey", ""))
        self.assertEqual(payload["scale"], {"method": "percentile", "p": [2, 98]})
        [source] = payload["provenance"]["sources"]
        self.assertEqual(source["products"], ["TEMPO_HCHO", "TEMPO_NO2"])
        self.assertNotIn("product", source)

        text = lineage([payload], area="New Jersey")
        self.assertEqual(
            text, "HCHO/NO2 ratio, New Jersey, June 1–20, 2024. "
            "Source: NASA LARC TEMPO TEMPO_HCHO_L3; NASA LARC TEMPO TEMPO_NO2_L3.",
        )
        uses = Uses()
        uses.drawn(payload, "Figure 1")
        self.assertEqual(uses.products, ["TEMPO_HCHO", "TEMPO_NO2"])
        # With no run left to read, the references come from what the figure itself recorded.
        printed = await document_methods(Uses(products=uses.products), user_id="user-a", reader=None)  # type: ignore[arg-type]
        self.assertEqual(len(printed.references), 2)
        self.assertIn("TEMPO_HCHO_L3", printed.references[0])
        self.assertIn("TEMPO_NO2_L3", printed.references[1])

    async def test_the_printed_and_exported_figures_label_the_colour_bar(self):
        payload = await self.drawn()
        figure = print_figures.draw_figure(payload)
        self.assertIn("HCHO/NO2 ratio", [ax.get_xlabel() for ax in figure.axes])
        self.assertTrue(_heatmap(payload).startswith(b"\x89PNG"))

    async def test_one_extreme_cell_does_not_stretch_the_scale(self):
        size = 20
        lats, lons = 40 + np.arange(size) * 0.02, -75 + np.arange(size) * 0.02
        top = np.tile(np.linspace(4.0, 16.0, size), (20, size, 1))
        top[:, 0, 0] = 4000.0
        result = await self.run_ratio(
            await self.hcho(top, lats=lats, lons=lons), await self.no2([4.0] * 20, lats=lats, lons=lons),
        )
        shown = await invoke(self.env, render_map, {"grid": result.handle})
        payload = self.env.context.artifacts.stored[shown.charts[0]]
        self.assertGreater(payload["statistics"]["max"], 900)
        self.assertLess(payload["vmax"], 4.5)

    async def test_the_sentences_read_the_same_in_a_report(self):
        result = await self.run_ratio(await self.hcho([8.0] * 20), await self.no2([4.0] * 20))
        self.assertEqual(reader_text(result.method), result.method)
        self.assertEqual(quantity_text("hcho_no2_ratio"), "HCHO/NO2 ratio")


class DifferenceOfRatiosTests(RatioCase):
    async def ratios(self) -> tuple[str, str]:
        no2 = await self.no2([4.0] * 20)
        first = await self.run_ratio(await self.hcho([8.0] * 20), no2)
        second = await self.run_ratio(await self.hcho([12.0] * 20), no2)
        return first.handle, second.handle

    async def test_its_map_is_titled_as_a_difference_and_credits_both_products(self):
        a, b = await self.ratios()
        for change, words, value in (("absolute", "difference", 1.0), ("percent", "percent change", 50.0)):
            with self.subTest(change):
                result = await invoke(self.env, compare.difference, {"a": a, "b": b, "change": change})
                self.assertAlmostEqual(result.summary["mean"], value)
                self.assertEqual((await self.record(result.handle)).parameters["products"], ["TEMPO_HCHO", "TEMPO_NO2"])
                shown = await invoke(self.env, render_map, {"grid": result.handle, "style": "diverging"})
                payload = self.env.context.artifacts.stored[shown.charts[0]]
                self.assertEqual(payload["title"], f"HCHO/NO2 ratio {words} over New Jersey")
                self.assertEqual(
                    lineage([payload], area="New Jersey"), f"HCHO/NO2 ratio {words}, New Jersey, June 1–20, 2024. "
                    "Source: NASA LARC TEMPO TEMPO_HCHO_L3; NASA LARC TEMPO TEMPO_NO2_L3.",
                )
                uses = Uses()
                uses.drawn(payload, "Figure 1")
                self.assertEqual(uses.products, ["TEMPO_HCHO", "TEMPO_NO2"])

    async def test_an_ordinary_difference_keeps_its_variable_and_records_no_products(self):
        a, b = await self.no2([4.0] * 20), await self.no2([6.0] * 20)
        result = await invoke(self.env, compare.difference, {"a": a, "b": b})
        self.assertEqual(list((await self.opened(result.handle)).data_vars), ["vertical_column_troposphere"])
        record = await self.record(result.handle)
        self.assertNotIn("products", record.parameters)
        self.assertEqual((record.descriptor.product, record.descriptor.quantity), ("TEMPO_NO2", "no2_tropospheric_column difference"))


class NoteTests(RatioCase):
    def test_the_note_says_how_to_call_it(self):
        body = load_notes(PACKS, load_registry()).get("hcho-no2-ratio").body
        self.assertIn('hours="midday"', body)
        self.assertIn("as retrieved, not averaged", body)

    async def test_the_note_arrives_with_either_input_and_with_the_ratio(self):
        notes = load_notes(PACKS, load_registry())
        a, b = await self.hcho([8.0] * 20), await self.no2([4.0] * 20)
        result = await self.run_ratio(a, b)
        for handle in (a, b, result.handle):
            self.assertIn("hcho-no2-ratio", [n.id for n in notes_in_play(notes, [await self.record(handle)])])

    async def test_an_unrelated_quantity_does_not_bring_it(self):
        notes = load_notes(PACKS, load_registry())
        record = await self.env.resolver.mint(
            user_id="user-a", conversation_id="conv-1", kind="grid", data=columns(1.0, None, name="so2"),
            descriptor=Descriptor(summary="SO2", quantity="so2_total_column"), operation="test.seed", created_at=NOW,
        )
        self.assertNotIn("hcho-no2-ratio", [n.id for n in notes_in_play(notes, [record])])


if __name__ == "__main__":
    unittest.main()
