"""Matching fire detections and monitor readings day by day.

Each day has the fires detected on it, the highest reading across the monitors
and whether any monitor was above the standard. A detection belongs to the
local standard-time day of its longitude, since a monitor's day is local. A
day FIRMS could not give has no fire count, which is not a count of zero.
Workflows run this; it is not offered to explorations.
"""
from __future__ import annotations

import datetime
from collections.abc import Sequence
from typing import Annotated, Any

import numpy as np
import pandas as pd
from pydantic import Field, JsonValue

from tta_backend.datasets.printing import prose_dates
from tta_backend.domain.charts.monitor_map import pollutant_for
from tta_backend.domain.monitors.pollutants import POLLUTANTS
from tta_backend.harness.capabilities.call import Call
from tta_backend.harness.capabilities.common import counted
from tta_backend.harness.capabilities.definition import Capability, Params, handle_param
from tta_backend.harness.capabilities.operations.common import derived
from tta_backend.harness.capabilities.operations.group import GROUP
from tta_backend.harness.capabilities.result import CapabilityResult
from tta_backend.harness.capabilities.shapes import points_frame, series_frame
from tta_backend.harness.handles.model import Period

__all__ = ["CAPABILITIES", "GROUP", "match_fire_days"]

NONE = "none"
NO_READINGS = "No day in the period has a monitor reading, so fires cannot be compared with readings."
ABOVE = "{pollutant} was above the standard on {high} of the {read} with readings."
NO_HIGH = "{pollutant} was not above the standard on any of the {read} with readings."
WITH_FIRES = "Fires were detected on {days} of them: {dates}."
WITHOUT_FIRES = "No fires were detected on {dates}, though {pollutant} was above the standard."
UNKNOWN_FIRES = "FIRMS has no data for {dates}, when {pollutant} was above the standard, so fires then are unknown."
NOT_HIGH = "Fires were also detected on {days} not above the standard, with the most on {busiest} ({n})."
COINCIDE = "Fires and high readings on the same day coincide; this does not show that the fires caused them."
LOCAL_DAYS = (
    "Fires are counted by local standard-time day, as the monitors' days are, so counts differ from those by UTC day; the "
    "last local day leaves out its evening."
)


class MatchParams(Params):
    fires: Annotated[str, handle_param("points"), Field(description="Fire detections.")]
    readings: Annotated[str, handle_param("series"), Field(description="Daily readings, one line per monitor.")]
    exceedances: Annotated[str, handle_param("table"), Field(description="The monitor days above the standard.")]
    monitors: Annotated[str, handle_param("points"), Field(description="The monitors, for their names.")]
    start: datetime.date
    end: datetime.date
    unread_days: list[datetime.date] = Field(default=[], description="Days with no FIRMS data.")


def _local_days(fires: pd.DataFrame) -> pd.Series:
    """Each detection's local standard-time day, as ISO text."""
    shift = pd.to_timedelta(np.round(fires["lon"].to_numpy(float) / 15), unit="h")
    return (fires["time"].dt.tz_localize(None) + shift).dt.strftime("%Y-%m-%d")


def _match(
    fires: pd.DataFrame, readings: pd.DataFrame, exceedances: pd.DataFrame, names: dict[str, str],
    days: Sequence[str], not_read: set[str], unit: str | None,
) -> pd.DataFrame:
    by_day = fires.groupby(_local_days(fires)) if len(fires) else None
    counts = by_day.size().to_dict() if by_day is not None else {}
    strongest = by_day["value"].max().to_dict() if by_day is not None else {}
    valid = readings.dropna(subset=["value"])
    top = valid.loc[valid.groupby(valid["time"].dt.strftime("%Y-%m-%d"))["value"].idxmax()] if len(valid) else valid
    highest = {f"{row.time:%Y-%m-%d}": (float(row.value), str(row.series)) for row in top.itertuples()}
    above = set(exceedances["date"].astype(str))
    rows = []
    for day in days:
        value, monitor = highest.get(day, (None, None))
        frp = strongest.get(day)
        rows.append({
            "date": day,
            "fire detections (local day)": None if day in not_read else int(counts.get(day, 0)),
            "strongest fire (MW)": None if frp is None or pd.isna(frp) else float(frp),
            "value": value, "unit": unit,
            "monitor": None if monitor is None else names.get(monitor, monitor),
            "above standard": "yes" if day in above else None if value is None else "no",
        })
    frame = pd.DataFrame(rows)
    return frame.astype({"fire detections (local day)": "Int64", "strongest fire (MW)": "float64", "value": "float64"})


def _prose(days: Sequence[str]) -> str:
    return prose_dates([datetime.date.fromisoformat(day) for day in days]) if len(days) else NONE


def _counted_fires(count: int, nearby_km: JsonValue) -> str:
    """A day's count with where and by which day it was counted, so it is not read as a UTC count of the area alone."""
    near = f" within {nearby_km:g} km" if isinstance(nearby_km, int | float) and nearby_km else ""
    return f"{counted(count, 'detection')}{near}, by local day"


async def _match_days(call: Call[MatchParams]) -> CapabilityResult:
    p = call.params
    fires, readings = points_frame(await call.open("fires")), series_frame(await call.open("readings")).reset_index(drop=True)
    monitors, exceedances = points_frame(await call.open("monitors")), await call.open("exceedances")
    source, fires_record = call.handle("readings"), call.handle("fires")
    days = [day.strftime("%Y-%m-%d") for day in pd.date_range(p.start, p.end, freq="D")]
    names = {str(row.id): str(row.name) for row in monitors[["id", "name"]].itertuples(index=False)}
    frame = await call.compute(
        _match, fires, readings, exceedances, names, days, {day.isoformat() for day in p.unread_days},
        source.descriptor.unit,
    )
    read = frame[frame["above standard"].notna()]
    if read.empty:
        return CapabilityResult(status="insufficient_evidence", reason=NO_READINGS)

    key = pollutant_for(source.descriptor.quantity)
    pollutant = POLLUTANTS[key].name if key in POLLUTANTS else "The reading"
    burned = (read["fire detections (local day)"] > 0).fillna(False).astype(bool)
    known, high = read["fire detections (local day)"].notna(), read["above standard"] == "yes"
    with_fires, without = list(read[high & burned]["date"]), list(read[high & known & ~burned]["date"])
    unknown, others = list(read[high & ~known]["date"]), read[~high & burned]

    readings_text = counted(len(read), "day")
    if high.any():
        disclosures = [ABOVE.format(pollutant=pollutant, high=int(high.sum()), read=readings_text)]
        if with_fires:
            disclosures.append(WITH_FIRES.format(days=len(with_fires), dates=_prose(with_fires)))
        if without:
            disclosures.append(WITHOUT_FIRES.format(dates=_prose(without), pollutant=pollutant))
        if unknown:
            disclosures.append(UNKNOWN_FIRES.format(dates=_prose(unknown), pollutant=pollutant))
    else:
        disclosures = [NO_HIGH.format(pollutant=pollutant, read=readings_text)]
    summary: dict[str, JsonValue] = {
        "days_with_readings": len(read),
        "days_above_standard": int(high.sum()),
        "above_with_fires": _prose(with_fires),
        "above_without_fires": _prose(without),
        "fires_not_above": _prose(list(others["date"])),
    }
    # Every day counts here, with a reading or not.
    counts = frame["fire detections (local day)"].fillna(0).astype(int)
    nearby_km = fires_record.parameters.get("nearby_km")
    if counts.max() > 0:
        top = frame.loc[counts.idxmax()]
        summary["busiest_fire_day"] = f"{_prose([top['date']])} ({_counted_fires(int(counts.max()), nearby_km)})"
    if len(others):
        busiest = others.loc[others["fire detections (local day)"].astype(int).idxmax()]
        most = int(busiest["fire detections (local day)"])
        summary["busiest_fires_not_above"] = f"{_prose([busiest['date']])} ({_counted_fires(most, nearby_km)})"
        disclosures.append(NOT_HIGH.format(
            days=counted(len(others), "day"), busiest=_prose([busiest["date"]]), n=counted(most, "detection"),
        ))
    disclosures += [COINCIDE, LOCAL_DAYS]
    products: list[JsonValue] = [str(fires_record.descriptor.product), str(source.descriptor.product)]
    record = await call.mint(
        "table", frame,
        derived(
            source, f"Fire detections and highest {pollutant} reading by local day",
            quantity=f"{source.descriptor.quantity} and fire detections", product=None,
            region=fires_record.descriptor.region, period=Period(start=p.start.isoformat(), end=p.end.isoformat()),
        ),
        parameters={**call.recorded, "products": products},
    )
    return call.done(record, summary=summary, values={"pollutant": pollutant}, disclosures=tuple(disclosures))


match_fire_days = Capability(
    name="operations.match_fire_days",
    description="Match fire detections with monitor readings day by day.",
    params=MatchParams,
    output_kind="table",
    label="Matching fires and readings by day",
    method=(
        "Fire detections were counted by local day and set beside the highest {pollutant} reading of each day, over "
        "{summary.days_with_readings} days with readings."
    ),
    retrieves=False,
    retry_safe=True,
    workflow_only=True,
    run=_match_days,
)

CAPABILITIES: tuple[Capability[Any], ...] = (match_fire_days,)
