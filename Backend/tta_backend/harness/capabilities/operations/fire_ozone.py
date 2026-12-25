"""Matching EMBER's modelled fire part of ozone with monitor readings, monitor by monitor and day by day.

A reading is the daily maximum 8-hour average, which is what EMBER models; it
is put in ppb, EMBER's unit. Readings and model values are paired by monitor
id and local day. A monitor-day that lacks either one keeps its row with the
gap shown, and a missing model value is never read as no fire effect.
Workflows run this; it is not offered to explorations.
"""
from __future__ import annotations

import datetime
from collections.abc import Iterable
from typing import Annotated, Any

import numpy as np
import pandas as pd
from pydantic import Field, JsonValue

from tta_backend.datasets.printing import prose_dates
from tta_backend.domain.monitors.pollutants import POLLUTANTS, convert
from tta_backend.domain.smoke.ember import nearest_cells
from tta_backend.harness.capabilities.call import Call
from tta_backend.harness.capabilities.common import counted
from tta_backend.harness.capabilities.definition import Capability, Params, handle_param
from tta_backend.harness.capabilities.operations.common import derived, refuse
from tta_backend.harness.capabilities.operations.group import GROUP
from tta_backend.harness.capabilities.result import CapabilityResult
from tta_backend.harness.capabilities.shapes import points_frame, series_frame
from tta_backend.harness.handles.model import Period

__all__ = ["CAPABILITIES", "GROUP", "match_fire_ozone"]

NONE = "none"
UNIT = "ppb"
OZONE = f"{POLLUTANTS['o3'].name} concentration"
MEASURED = "measured (ppb)"
ABOVE_STANDARD = "above standard"
MODELLED = "modelled with fires (ppb)"
FIRE = "modelled fire part (ppb)"
DIFFERENCE = "model minus measured (ppb)"
BAND = "fire part band"
# In 2023 EMBER's foreign run removes Canadian fires only.
FOREIGN = "Canadian and Mexican fire part (ppb)"
FOREIGN_2023 = "Canadian fire part (ppb)"
BANDS = {"large": "large", "moderate": "moderate", "between": "between minimal and moderate", "minimal": "minimal"}
BAND_TEXT = {
    "large": "large (10 ppb or more)",
    "moderate": "moderate (3 to under 10 ppb)",
    "between": "between minimal and moderate (2 to under 3 ppb)",
    "minimal": "minimal (under 2 ppb)",
}

NO_PAIRS = (
    "No monitor has both an ozone reading and an EMBER value on the same day in the period, so the modelled fire part "
    "cannot be set beside the readings. This says nothing about whether fires affected ozone."
)
ABOVE = "Ozone was above the standard at one or more monitors on {high} of the {read} with readings: {dates}."
NO_HIGH = "Ozone was not above the standard at these monitors on any of the {read} with readings."
ON_BAND = "On {dates}, the largest modelled fire part at a monitor above the standard was {band}."
NOT_MODELLED = (
    "EMBER has no value for {dates} at the monitors above the standard, so the modelled fire part there is unknown, "
    "not zero."
)
SOME_NOT_MODELLED = "On {dates}, EMBER has no value for some of the monitors above the standard."
NO_READING = "{count} with an EMBER value had no reading and could not be compared."
NOT_COVERED = "{count} with a reading had no EMBER value and could not be compared."
BIAS = "EMBER's ozone was on average {size} ppb {side} than measured, over {pairs} with both."
NO_BIAS = "EMBER's ozone equalled the measured ozone on average, over {pairs} with both."
SHARED = "These monitors share a 36 km model grid cell, so their modelled values are the same: {groups}."
READINGS = (
    "Measured ozone is the daily maximum 8-hour average, shown in ppb. Whether it is above the standard follows "
    "EPA's rule of dropping digits past 0.001 ppm, so 70.9 ppb is not above 70."
)
SCREENING = (
    "EMBER's fire parts are screening-level estimates, not precise ppb; how well the model matches the monitors must be "
    "weighed with them."
)
NOT_CAUSE = (
    "A modelled fire part, however large, does not show that fires caused a day above the standard; that needs other "
    "evidence too."
)
NOT_SUBTRACTED = (
    "The modelled fire part is not taken from the measured ozone: the two come from different sources and the "
    "difference is not what the monitor would have read without fires."
)


class MatchParams(Params):
    modelled: Annotated[str, handle_param("table"), Field(description="EMBER's daily values at the monitors.")]
    readings: Annotated[str, handle_param("series"), Field(description="Daily ozone readings, one line per monitor.")]
    exceedances: Annotated[str, handle_param("table"), Field(description="The monitor days above the standard.")]
    monitors: Annotated[str, handle_param("points"), Field(description="The monitors, for their names.")]
    start: datetime.date
    end: datetime.date


def _labels(monitors: pd.DataFrame) -> dict[str, str]:
    """Each monitor's name by id, with the id added where monitors share a name."""
    names = {str(row.id): str(row.name) for row in monitors[["id", "name"]].itertuples(index=False)}
    repeated = {name for name in names.values() if list(names.values()).count(name) > 1}
    return {site: f"{name} ({site})" if name in repeated else name for site, name in names.items()}


def _match(
    modelled: pd.DataFrame, readings: pd.DataFrame, exceedances: pd.DataFrame, start: datetime.date, end: datetime.date,
    factor: float,
) -> pd.DataFrame:
    """One row per monitor and day with a reading or a model value, unrounded; ``factor`` puts readings in ppb."""
    valid = readings.dropna(subset=["value"])
    measured = pd.DataFrame({
        "date": valid["time"].dt.strftime("%Y-%m-%d").astype(object), "site_id": valid["series"].astype(str),
        "measured": valid["value"] * factor,
    })
    columns = ["modelled_ozone", "fire_ozone", "foreign_fire_ozone", "band"]
    model = modelled[["date", "site_id", *columns]].astype({"date": str, "site_id": str})
    model = model[model[["modelled_ozone", "fire_ozone"]].notna().any(axis=1)]
    frame = measured.merge(model, on=["date", "site_id"], how="outer", validate="one_to_one")
    frame = frame[frame["date"].between(start.isoformat(), end.isoformat())]
    above = set(zip(exceedances["date"].astype(str), exceedances["site_id"].astype(str), strict=True))
    frame["above"] = [key in above for key in zip(frame["date"], frame["site_id"], strict=True)]
    frame["difference"] = frame["modelled_ozone"] - frame["measured"]
    return frame.sort_values(["date", "site_id"], kind="stable").reset_index(drop=True)


def _table(frame: pd.DataFrame, labels: dict[str, str]) -> pd.DataFrame:
    foreign = FOREIGN_2023 if set(frame["date"].str[:4]) == {"2023"} else FOREIGN
    return pd.DataFrame({
        "date": frame["date"],
        "monitor": [labels.get(site, site) for site in frame["site_id"]],
        MEASURED: frame["measured"].round(1),
        ABOVE_STANDARD: [
            "yes" if above else None if pd.isna(value) else "no"
            for above, value in zip(frame["above"], frame["measured"], strict=True)
        ],
        MODELLED: frame["modelled_ozone"].round(1),
        FIRE: frame["fire_ozone"].round(1),
        foreign: frame["foreign_fire_ozone"].round(1),
        BAND: [BANDS.get(band) if isinstance(band, str) else None for band in frame["band"]],
        DIFFERENCE: frame["difference"].round(1),
    })


def _shared_cells(modelled: pd.DataFrame, labels: dict[str, str]) -> list[list[str]]:
    """The monitors that lie in one model cell, for each cell holding several."""
    places = modelled.drop_duplicates("site_id")
    cells = nearest_cells(places["lat"].to_numpy(float), places["lon"].to_numpy(float))
    held: dict[tuple[int, int], list[str]] = {}
    for site, row, col in zip(places["site_id"].astype(str), cells.rows, cells.cols, strict=True):
        held.setdefault((int(row), int(col)), []).append(labels.get(site, site))
    return [names for names in held.values() if len(names) > 1]


def _prose(days: Iterable[str]) -> str:
    found = [datetime.date.fromisoformat(day) for day in days]
    return prose_dates(found) if found else NONE


def _days_by_band(high: pd.DataFrame) -> dict[str, list[str]]:
    """Each day above the standard under the band of the largest fire part among the monitors above it."""
    days: dict[str, list[str]] = {band: [] for band in BANDS}
    known = high.dropna(subset=["fire_ozone"])
    for index in known.groupby("date")["fire_ozone"].idxmax():
        days[str(known.at[index, "band"])].append(str(known.at[index, "date"]))
    return days


def _bias(differences: pd.Series) -> str:
    pairs = counted(len(differences), "monitor-day")
    size = round(float(differences.mean()), 1)
    if size == 0:
        return NO_BIAS.format(pairs=pairs)
    return BIAS.format(size=f"{abs(size):g}", side="higher" if size > 0 else "lower", pairs=pairs)


async def _match_ozone(call: Call[MatchParams]) -> CapabilityResult:
    p = call.params
    source, model_record = call.handle("readings"), call.handle("modelled")
    unit = source.descriptor.unit
    if source.descriptor.quantity != OZONE:
        raise refuse(call, "variable_mismatch", a=source.descriptor.quantity, b="ozone")
    factor = convert(1.0, unit, UNIT)
    if factor is None:
        raise refuse(call, "unit_mismatch", a=unit, b=UNIT)
    modelled, readings = await call.open("modelled"), series_frame(await call.open("readings"))
    exceedances, monitors = await call.open("exceedances"), points_frame(await call.open("monitors"))
    labels = _labels(monitors)
    frame = await call.compute(_match, modelled, readings, exceedances, p.start, p.end, factor)
    differences = frame["difference"].dropna()
    if differences.empty or frame["fire_ozone"].isna().all():
        return CapabilityResult(status="insufficient_evidence", reason=NO_PAIRS)

    has_reading, has_model = frame["measured"].notna(), frame["fire_ozone"].notna()
    high = frame[frame["above"]]
    high_days = sorted(set(high["date"]))
    by_band = _days_by_band(high)
    known_days = {day for days in by_band.values() for day in days}
    unknown = [day for day in high_days if day not in known_days]
    partly = sorted(set(high[high["fire_ozone"].isna()]["date"]) - set(unknown))
    top = frame.loc[frame["fire_ozone"].idxmax()]
    top_day, top_monitor = str(top["date"]), labels.get(str(top["site_id"]), str(top["site_id"]))
    read_days = frame[has_reading]["date"].nunique()

    readings_text = counted(read_days, "day")
    if high_days:
        disclosures = [ABOVE.format(high=len(high_days), read=readings_text, dates=_prose(high_days))]
        disclosures += [ON_BAND.format(dates=_prose(days), band=BAND_TEXT[band]) for band, days in by_band.items() if days]
        if unknown:
            disclosures.append(NOT_MODELLED.format(dates=_prose(unknown)))
        if partly:
            disclosures.append(SOME_NOT_MODELLED.format(dates=_prose(partly)))
    else:
        disclosures = [NO_HIGH.format(read=readings_text)]
    disclosures.append(_bias(differences))
    for template, count in (
        (NOT_COVERED, int((has_reading & ~has_model).sum())), (NO_READING, int((~has_reading & has_model).sum())),
    ):
        if count:
            disclosures.append(template.format(count=counted(count, "monitor-day")))
    shared = await call.compute(_shared_cells, modelled, labels)
    if shared:
        disclosures.append(SHARED.format(groups="; ".join(", ".join(names) for names in shared)))
    disclosures += [READINGS, SCREENING, NOT_CAUSE, NOT_SUBTRACTED]

    summary: dict[str, JsonValue] = {
        "monitor_days_compared": len(differences),
        "days_with_readings": read_days,
        "days_above_standard": len(high_days),
        "above_with_large_impact": _prose(by_band["large"]),
        "above_with_moderate_impact": _prose(by_band["moderate"]),
        "above_between_minimal_and_moderate": _prose(by_band["between"]),
        "above_with_minimal_impact": _prose(by_band["minimal"]),
        "above_not_modelled": _prose(unknown),
        "largest_fire_impact": f"{float(np.round(top['fire_ozone'], 1)):.1f} ppb on {_prose([top_day])} at {top_monitor}",
        "mean_bias": round(float(differences.mean()), 1),
    }
    above_differences = high["difference"].dropna()
    if len(above_differences):
        summary["mean_bias_above_standard"] = round(float(above_differences.mean()), 1)
    products: list[JsonValue] = [str(model_record.descriptor.product), str(source.descriptor.product)]
    record = await call.mint(
        "table", _table(frame, labels),
        derived(
            source, "EMBER modelled fire part of ozone beside monitor readings, by monitor and local day",
            quantity=f"{OZONE} and modelled fire part", unit=UNIT, product=None,
            region=model_record.descriptor.region, period=Period(start=p.start.isoformat(), end=p.end.isoformat()),
        ),
        parameters={**call.recorded, "products": products},
    )
    return call.done(
        record, summary=summary,
        values={"largest_impact_day": top_day, "map_title": f"Modelled fire part of daily maximum 8-hour ozone, {_prose([top_day])}"},
        disclosures=tuple(disclosures),
    )


match_fire_ozone = Capability(
    name="operations.match_fire_ozone",
    description="Match EMBER's modelled fire part of ozone with monitor readings, by monitor and day.",
    params=MatchParams,
    output_kind="table",
    label="Matching modelled fire ozone and readings",
    method=(
        "EPA EMBER's modelled ozone and its fire part were set beside each monitor's daily maximum 8-hour ozone by "
        "local day, over {summary.monitor_days_compared} monitor-days with both; readings were converted to ppb and "
        "left otherwise unchanged."
    ),
    retrieves=False,
    retry_safe=True,
    workflow_only=True,
    run=_match_ozone,
)

CAPABILITIES: tuple[Capability[Any], ...] = (match_fire_ozone,)
