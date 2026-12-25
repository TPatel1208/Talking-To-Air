"""Averages over chosen days: each local day is averaged first, then the days, so every day counts the same."""
from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass

import numpy as np
import pandas as pd

from tta_backend.domain.analysis.wind import vector_wind

# AQS's own rule for a valid daily value: three quarters of the hours.
MIN_HOURS_FRACTION = 0.75


@dataclass(frozen=True)
class DailyMeans:
    """``days``: one row per line and local day (series, date, hours, value and any wind vector u, v).
    ``partial``: the days left out for holding too few hours. ``expected``: the hours a whole day holds here;
    None for daily values, which have no hours."""

    days: pd.DataFrame
    partial: pd.DataFrame
    expected: int | None


def daily_means(frame: pd.DataFrame, offset: float | None, hours: tuple[int, int] | None = None) -> DailyMeans:
    """Each line's mean for each local day.

    ``offset`` is the hours from UTC to local standard time; None means the times are dates already. ``hours``
    keeps local hours from the first up to, not including, the second. Values within one hour are averaged
    first. A whole day holds every hour of the day seen anywhere in the data, so a source that reports in
    daylight only is judged against those hours; a day with under three quarters of them is left out.
    """
    fields = [c for c in ("value", "u", "v") if c in frame]
    kept = frame[np.isfinite(frame["value"].astype(float))]
    if offset is None:
        days = kept.assign(date=kept["time"].dt.strftime("%Y-%m-%d")).groupby(["series", "date"], as_index=False)[fields].mean()
        return DailyMeans(days.assign(hours=pd.NA), days.iloc[:0], None)
    local = kept["time"] + pd.Timedelta(hours=offset)
    kept = kept.assign(date=local.dt.strftime("%Y-%m-%d"), hour=local.dt.hour)
    if hours is not None:
        kept = kept[(kept["hour"] >= hours[0]) & (kept["hour"] < hours[1])]
    expected = int(kept["hour"].nunique())
    hourly = kept.groupby(["series", "date", "hour"], as_index=False)[fields].mean()
    grouped = hourly.groupby(["series", "date"])
    days = grouped[fields].mean().assign(hours=grouped.size()).reset_index()
    whole = days["hours"] >= MIN_HOURS_FRACTION * expected
    return DailyMeans(days[whole].reset_index(drop=True), days[~whole].reset_index(drop=True), expected)


def group_rows(days: pd.DataFrame, chosen: Collection[str]) -> pd.DataFrame:
    """One row per line over the ``chosen`` dates: the mean of its daily means, how many days, the lowest and
    highest daily mean, and for wind the direction and speed of the vector mean."""
    rows = []
    for line, group in days[days["date"].isin(list(chosen))].groupby("series", sort=True):
        row = {
            "series": str(line), "mean": float(group["value"].mean()), "days": len(group),
            "lowest": float(group["value"].min()), "highest": float(group["value"].max()),
        }
        if "u" in group:
            row["vector_speed"], row["direction"] = vector_wind(float(group["u"].mean()), float(group["v"].mean()))
        rows.append(row)
    columns = ["series", "mean", "days", "lowest", "highest", *(["vector_speed", "direction"] if "u" in days else [])]
    return pd.DataFrame(rows, columns=columns)


__all__ = ["MIN_HOURS_FRACTION", "DailyMeans", "daily_means", "group_rows"]
