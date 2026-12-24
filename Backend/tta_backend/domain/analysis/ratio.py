"""The ratio of two column fields: paired in time, averaged, then divided.

Only cells and time steps valid in both fields take part, so a scan one field
lost to cloud does not weigh on the other's mean. Each field is averaged over
those steps and the means are divided: a ratio of means. A mean of ratios
would be ruled by the steps whose denominator is near zero.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from tta_backend.domain import xarray_ops
from tta_backend.domain.aggregation.aggregation_service import cadence_buckets, cos_lat_weights
from tta_backend.domain.analysis.comparison import pair_cells

# Two scan start times this close are one scan. TEMPO's products are cut from the same scans and record the
# same start; its scans are many minutes apart, so a neighbouring scan is never taken instead.
SCAN_TOLERANCE = pd.Timedelta(minutes=1)
# Local solar hours counted as early afternoon: two hours either side of OMI's 13:30 overpass.
MIDDAY_HOURS = (11.5, 15.5)
PERCENTILES = (5, 25, 75, 95)


@dataclass(frozen=True)
class TimePairs:
    """The positions of the steps the two time axes share, and how those steps fall in local time."""

    numerator: list[int]
    denominator: list[int]
    # Local solar days, one per pair.
    days: list[str]
    # Local solar hours, one per pair; None when the axis holds dates, not instants.
    hours: list[float] | None


def pair_times(numerator: xr.DataArray, denominator: xr.DataArray) -> TimePairs:
    """Each numerator step with the denominator step at the same time, each step used once."""
    a = pd.DatetimeIndex(np.atleast_1d(numerator["time"].values))
    b = pd.DatetimeIndex(np.atleast_1d(denominator["time"].values))
    left: list[int] = []
    right: list[int] = []
    for i, stamp in enumerate(a):
        gaps = np.abs((b - stamp).to_numpy())
        j = int(np.argmin(gaps)) if gaps.size else -1
        if j >= 0 and gaps[j] <= SCAN_TOLERANCE.to_timedelta64() and j not in right:
            left.append(i)
            right.append(j)
    paired = a[left]
    if len(a) and (a == a.normalize()).all():
        return TimePairs(left, right, [str(t.date()) for t in paired], None)
    local = paired + pd.Timedelta(hours=float(numerator["lon"].mean()) / 15)
    return TimePairs(left, right, [str(t.date()) for t in local], [t.hour + t.minute / 60 for t in local])


def in_midday(hour: float) -> bool:
    return MIDDAY_HOURS[0] <= hour <= MIDDAY_HOURS[1]


def keep_midday(pairs: TimePairs) -> TimePairs:
    """The pairs in early afternoon; the axis must hold instants."""
    assert pairs.hours is not None
    kept = [i for i, hour in enumerate(pairs.hours) if in_midday(hour)]
    return TimePairs(
        [pairs.numerator[i] for i in kept], [pairs.denominator[i] for i in kept],
        [pairs.days[i] for i in kept], [pairs.hours[i] for i in kept],
    )


class _BucketMean:
    """A per-cell mean built one step at a time, each cadence bucket weighing the same, as ``reduce_over_time`` gives.

    The steps of a bucket are added together, then ``close`` folds the bucket in.
    """

    def __init__(self, shape: tuple[int, ...]) -> None:
        self._sum, self._count = np.zeros(shape), np.zeros(shape, dtype=np.int32)
        self._total, self._buckets = np.zeros(shape), np.zeros(shape, dtype=np.int32)

    def add(self, values: np.ndarray, valid: np.ndarray) -> None:
        np.add(self._sum, values, out=self._sum, where=valid)
        self._count += valid

    def close(self) -> None:
        held = self._count > 0
        self._total[held] += self._sum[held] / self._count[held]
        self._buckets += held
        self._sum.fill(0.0)
        self._count.fill(0)

    def mean(self) -> np.ndarray:
        held = self._buckets > 0
        mean = np.full(self._total.shape, np.nan)
        mean[held] = self._total[held] / self._buckets[held]
        return mean


def _step(field: xr.DataArray, position: int | None) -> xr.DataArray:
    """One time step of a field, or the field itself without time, as (lat, lon)."""
    step = field if position is None else field.isel(time=position, drop=True)
    return step.transpose("lat", "lon")


def ratio_of_means(
    numerator: xr.DataArray, denominator: xr.DataArray, *, pairs: TimePairs | None, cadence: str, floor: float,
) -> dict[str, Any]:
    """The ratio field and what went into it.

    ``pairs`` is None for two maps without time. A cell is hidden where the
    denominator's mean is under ``floor`` or, failing that, where the
    numerator's mean is not positive. ``paired_fraction`` is the values valid
    in both over the values valid in either, on the steps used.

    Steps are read one at a time, so the memory used does not grow with their number.
    """
    grid = _step(numerator, None if pairs is None else 0)
    shape = grid.shape
    top_mean, bottom_mean = _BucketMean(shape), _BucketMean(shape)
    day_count, day_held = np.zeros(shape, dtype=np.int32), np.zeros(shape, dtype=bool)
    paired = either = 0
    used: list[int] = []

    steps: list[tuple[int | None, int | None]] = [(None, None)]
    buckets, days = ["all"], ["all"]
    if pairs is not None:
        times = np.atleast_1d(numerator["time"].values)[pairs.numerator]
        labels = cadence_buckets(times, cadence)
        # In time order, so the steps of a bucket, and of a day, follow each other.
        order = [int(i) for i in np.argsort(times, kind="stable")]
        steps = [(pairs.numerator[i], pairs.denominator[i]) for i in order]
        buckets = ["all"] * len(order) if labels is None else [str(labels[i]) for i in order]
        days = [pairs.days[i] for i in order]
    for n, (i, j) in enumerate(steps):
        first, second = _step(numerator, i), _step(denominator, j)
        top, bottom = (np.asarray(side.values) for side in pair_cells(first, second))
        both = np.isfinite(top) & np.isfinite(bottom)
        found = int(both.sum())
        paired += found
        either += int(np.isfinite(first.values).sum()) + int(np.isfinite(second.values).sum()) - found
        if found:
            used.append(n)
            top_mean.add(top, both)
            bottom_mean.add(bottom, both)
            day_held |= both
        last = n + 1 == len(steps)
        if last or buckets[n + 1] != buckets[n]:
            top_mean.close()
            bottom_mean.close()
        if last or days[n + 1] != days[n]:
            day_count += day_held
            day_held.fill(False)

    out: dict[str, Any] = {"paired_cells": 0, "steps_used": 0, "days": [], "hours": None}
    if not paired:
        return out
    top_field, bottom_field = grid.copy(data=top_mean.mean()), grid.copy(data=bottom_mean.mean())
    held = xarray_ops.isfinite(bottom_field)
    low = held & (bottom_field < floor)
    not_positive = held & ~low & (top_field <= 0)
    field = (top_field / bottom_field).where(held & ~low & ~not_positive)
    out.update(
        field=field, paired_cells=int(held.sum()), paired_fraction=paired / either,
        hidden_low=int(low.sum()), hidden_not_positive=int(not_positive.sum()),
        cells=int(xarray_ops.isfinite(field).sum()),
    )
    if pairs is not None:
        out["steps_used"] = len(used)
        out["days"] = sorted({days[n] for n in used})
        out["hours"] = None if pairs.hours is None else [pairs.hours[order[n]] for n in used]
        out["median_days"] = float(np.median(day_count[day_count > 0]))
    return out


def percentiles(field: xr.DataArray) -> dict[str, float]:
    values = np.asarray(field.values, dtype=float)
    values = values[np.isfinite(values)]
    found = {f"percentile_{p}": float(np.percentile(values, p)) for p in PERCENTILES}
    return {"median": float(np.median(values)), **found}


def class_shares(field: xr.DataArray, low: float, high: float) -> tuple[float, float, float]:
    """The cos(latitude)-weighted share of the valid area below ``low``, from ``low`` to ``high``, and above ``high``."""
    by_latitude = cos_lat_weights(field)
    weights = xr.ones_like(field) if by_latitude is None else xr.ones_like(field) * by_latitude
    valid = np.isfinite(field)
    total = float(weights.where(valid).sum())
    below = float(weights.where(valid & (field < low)).sum()) / total
    above = float(weights.where(valid & (field > high)).sum()) / total
    return below, 1.0 - below - above, above
