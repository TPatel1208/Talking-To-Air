"""Each line of a series summarised on its own: one row per line, such as one per monitor."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Day columns are made for at most this many days, so the table stays readable.
MAX_DAY_COLUMNS = 31
STAT_COLUMNS = ["min", "mean", "max", "count"]


def line_summaries(frame: pd.DataFrame, max_day_columns: int = MAX_DAY_COLUMNS) -> tuple[pd.DataFrame, bool]:
    """One row per line with a valid value: its minimum, mean and maximum and how many values it has, highest
    maximum first, and whether each UTC day's value is a column too.

    Day columns are made when every line has at most one value a day and there are at most
    ``max_day_columns`` days; a day a line has no value for is empty."""
    valid = frame[np.isfinite(frame["value"].astype(float)) & frame["series"].notna()].copy()
    if valid.empty:
        return pd.DataFrame(columns=["series", *STAT_COLUMNS]), False
    valid["value"] = valid["value"].astype(float)
    valid["series"] = valid["series"].astype(str)
    valid["date"] = pd.to_datetime(valid["time"], utc=True).dt.date.astype(str)
    grouped = valid.groupby("series", sort=False)["value"]
    table = pd.DataFrame({
        "min": grouped.min(), "mean": grouped.mean(), "max": grouped.max(), "count": grouped.count(),
    })
    days = sorted(valid["date"].unique())
    by_day = not valid.duplicated(["series", "date"]).any() and len(days) <= max_day_columns
    if by_day:
        wide = valid.pivot(index="series", columns="date", values="value").reindex(columns=days)
        table = wide.join(table)
    table = table.reset_index().rename(columns={"index": "series"})
    table["count"] = table["count"].astype(int)
    table = table.sort_values(["max", "series"], ascending=[False, True], kind="stable").reset_index(drop=True)
    table.columns = [str(c) for c in table.columns]
    return table, by_day
