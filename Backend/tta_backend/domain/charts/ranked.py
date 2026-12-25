"""Every daily value at a monitor from highest to lowest, with chosen days marked."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd


def reference_text(value: float, units: str) -> str:
    """A percentile as it prints everywhere: to the hundredth part of a reading's last digit, so that a day above it
    never prints as equal to it."""
    least, most = (3, 5) if units == "ppm" else (1, 3)
    whole, _, digits = f"{value:.{most}f}".partition(".")
    return f"{whole}.{digits.rstrip('0').ljust(least, '0')}"


def ranked_payload(
    values_by_date: pd.DataFrame,
    *,
    title: str,
    variable: str,
    units: str,
    highlighted_days: Sequence[str],
    reference: tuple[str, float] | None,
) -> dict[str, Any]:
    """The ``ranked`` chart payload, before its reproducibility blocks.

    ``values_by_date`` has one row per day: ``date`` (ISO) and ``value``. Days of
    equal value are ordered by date. A day without a finite value is skipped, and
    so is a highlighted day that has none; ``unmarked`` lists those. Raises ValueError when no value is
    left or a day has more than one.
    """
    frame = pd.DataFrame({
        "date": values_by_date["date"].astype(str).str.slice(0, 10),
        "value": pd.to_numeric(values_by_date["value"], errors="coerce").astype("float64"),
    })
    frame = frame[np.isfinite(frame["value"])]
    if frame.empty:
        raise ValueError("there are no daily values to rank")
    repeated = frame["date"][frame["date"].duplicated()]
    if len(repeated):
        raise ValueError(f"more than one value for {repeated.iloc[0]}; a ranking needs one value per day")
    frame = frame.sort_values(["value", "date"], ascending=[False, True], kind="stable")
    dates = [str(d) for d in frame["date"]]
    values = [float(v) for v in frame["value"]]
    chosen = {str(day)[:10] for day in highlighted_days}
    return {
        "type": "ranked",
        "title": title,
        "variable": variable,
        "units": units,
        "values": values,
        "dates": dates,
        "highlighted": [
            {"date": date, "value": value, "position": position}
            for position, (date, value) in enumerate(zip(dates, values, strict=True), start=1)
            if date in chosen
        ],
        "reference": None if reference is None else {
            "label": reference[0], "value": float(reference[1]), "text": reference_text(float(reference[1]), units),
        },
        "unmarked": sorted(chosen - set(dates)),
    }


def shared_rank(values: Sequence[float], value: float) -> tuple[int, bool]:
    """A value's rank among ``values``, 1 the highest, and whether other days tie with it.

    Tied days share the rank of the first of them, while each keeps its own
    ``position`` on the axis.
    """
    above = sum(1 for v in values if v > value)
    return above + 1, sum(1 for v in values if v == value) > 1


__all__ = ["ranked_payload", "reference_text", "shared_rank"]
