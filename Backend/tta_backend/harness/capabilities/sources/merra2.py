"""Hourly weather maps from NASA's MERRA-2 reanalysis model, through the earthdata service.

``get_data`` is two-phase like satellite retrieval, and reads one fixed
collection per variable. The service delivers MERRA-2's own units, so each
retrieval is recorded as it came and the result is a grid made from it, masked
to the area and converted to the shared unit. Every later step opens that grid
as stored, so no reader has to know the published unit.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, timedelta
from typing import Annotated, Any, Literal, Self

import numpy as np
import xarray as xr
from pydantic import Field, JsonValue, model_validator

from tta_backend.datasets.registry import load_registry
from tta_backend.domain.earthdata.opening import MaskedGrid, combine, quality_summary
from tta_backend.domain.earthdata.retrieval import size_gate, span_time_range
from tta_backend.domain.weather.variables import VARIABLES, WeatherSource
from tta_backend.harness.capabilities.call import Call
from tta_backend.harness.capabilities.common import counted, short
from tta_backend.harness.capabilities.definition import Capability, Params, handle_param
from tta_backend.harness.capabilities.grids import open_grid
from tta_backend.harness.capabilities.registry import Group
from tta_backend.harness.capabilities.result import CapabilityResult, JobRef, Question
from tta_backend.harness.capabilities.sources.areas import AreaFacts, area_facts
from tta_backend.harness.capabilities.sources.satellite import (
    CONNECTOR,
    DateList,
    DateSpan,
    RequestDates,
    Role,
    count_granules,
    define_aoi,
    find_dataset,
    job_entries,
    nearest_with_data,
    period_of,
    wait_for_jobs,
)
from tta_backend.harness.handles.model import Descriptor, HandleRecord
from tta_backend.harness.trace import FailureCategory, StepFailure

PRODUCT = "NASA MERRA-2"

LAT_STEP, LON_STEP = 0.5, 0.625
MAX_RANGE_DAYS = 366
# The service's fallback route reads at most 50 daily files per job.
MAX_JOB_DAYS = 50
# A month is published as a whole, 2 to 4 weeks after it ends; past this wait an absent day is a gap.
PUBLISHED_AFTER_MONTH = timedelta(days=35)
_NAME_CHARS = 120
_LISTED = 10

_Fields = Mapping[str, xr.DataArray]


def _humidity(fields: _Fields) -> xr.DataArray:
    """Relative humidity over liquid water, in %, from 2 m temperature (K), specific humidity and pressure (Pa)."""
    celsius = fields["T2M"] - 273.15
    saturation = 611.2 * np.exp(17.62 * celsius / (243.12 + celsius))
    vapour = fields["QV2M"] * fields["PS"] / (0.622 + 0.378 * fields["QV2M"])
    return (100.0 * vapour / saturation).clip(max=100.0)


@dataclass(frozen=True)
class _Source:
    """Where one shared variable comes from: its collection, the fields read with the unit each is
    published in, and how they become the shared unit."""

    product: str
    fields: Mapping[str, str]
    convert: Callable[[_Fields], xr.DataArray]
    how: str
    note: str = ""

    @property
    def names(self) -> str:
        return ", ".join(self.fields)


def _one(product: str, name: str, unit: str, how: str, *, scale: float = 1.0, offset: float = 0.0, note: str = "") -> _Source:
    return _Source(product, {name: unit}, lambda fields: fields[name] * scale + offset, how, note)


_BELOW_GROUND = "Cells are empty where the ground is higher than this pressure level."
_KELVIN = "converted from K to degC"

SOURCES: Mapping[str, _Source] = {
    "air_temperature": _one("MERRA2_SLV", "T2M", "K", _KELVIN, offset=-273.15),
    "dew_point": _one("MERRA2_SLV", "T2MDEW", "K", _KELVIN, offset=-273.15),
    "relative_humidity": _Source(
        "MERRA2_SLV", {"T2M": "K", "QV2M": "kg kg-1", "PS": "Pa"}, _humidity,
        "computed in % from the 2 m temperature and specific humidity and the surface pressure",
        "MERRA-2 publishes no 2 m relative humidity: it was computed here over liquid water from hourly mean fields, "
        "with values above 100% set to 100%.",
    ),
    "eastward_wind": _one("MERRA2_SLV", "U10M", "m s-1", "kept in m/s as published"),
    "northward_wind": _one("MERRA2_SLV", "V10M", "m s-1", "kept in m/s as published"),
    "sea_level_pressure": _one("MERRA2_SLV", "SLP", "Pa", "converted from Pa to hPa", scale=0.01),
    "precipitation": _one(
        "MERRA2_FLX", "PRECTOTCORR", "kg m-2 s-1", "converted from kg m-2 s-1 to mm in each hour", scale=3600.0,
        note="Precipitation is MERRA-2's bias-corrected total, which is adjusted with precipitation observations.",
    ),
    "solar_radiation": _one("MERRA2_RAD", "SWGDN", "W m-2", "kept in W/m^2 as published"),
    "cloud_cover": _one("MERRA2_RAD", "CLDTOT", "1", "converted from a fraction to %", scale=100.0),
    "mixing_height": _one(
        "MERRA2_FLX", "PBLH", "m", "kept in m as published",
        note="Mixing height is the model's own planetary boundary layer height; other models define it differently.",
    ),
    "temperature_850hpa": _one("MERRA2_SLV", "T850", "K", _KELVIN, offset=-273.15, note=_BELOW_GROUND),
    "height_850hpa": _one("MERRA2_SLV", "H850", "m", "kept in m as published", note=_BELOW_GROUND),
    "eastward_wind_850hpa": _one("MERRA2_SLV", "U850", "m s-1", "kept in m/s as published", note=_BELOW_GROUND),
    "northward_wind_850hpa": _one("MERRA2_SLV", "V850", "m s-1", "kept in m/s as published", note=_BELOW_GROUND),
    "height_500hpa": _one("MERRA2_SLV", "H500", "m", "kept in m as published", note=_BELOW_GROUND),
    "surface_pressure": _one("MERRA2_SLV", "PS", "Pa", "converted from Pa to hPa", scale=0.01),
}

GROUP = Group(
    name="sources.merra2",
    description="Hourly weather maps worldwide since 1980 from NASA's MERRA-2 reanalysis model, on a coarse grid.",
    notes=(
        "get_data takes one weather variable, an area handle from sources.areas.resolve, and UTC dates with their role: "
        "subject (the day being studied, never substituted), comparison (days without data are dropped and listed) or "
        "range (gaps are allowed and counted). It returns an hourly grid in the shared unit, each hour an average "
        "stamped at its half hour. The values are modelled, not measured, in cells of 0.5 by 0.625 degrees, so a city or "
        "county gets one or a few cells. For a time series at a place or over an area, pass the grid to "
        "operations.regional_series. Wind comes as eastward_wind and northward_wind: retrieve both over the same area "
        "and dates and use operations.wind_from_components for speed or direction. Months are published whole, 2 to 4 "
        "weeks after they end. A UTC day is not a local day. A large retrieval asks the user by itself."
    ),
)

WEATHER_SOURCE = WeatherSource(
    group=GROUP.name,
    product=PRODUCT,
    kind="model",
    variables=tuple(SOURCES),
    outputs="Hourly grids over an area.",
    coverage="global",
    resolution="0.5 degrees of latitude by 0.625 of longitude (roughly 50 km), hourly averages",
    record="1980-01-01 onwards",
    latency="published monthly, 2 to 4 weeks after the month ends",
    limits=f"up to {MAX_RANGE_DAYS} days in a range or 31 separate dates",
    access=f"the {CONNECTOR} connector",
    caveats=(
        "A reanalysis: a model constrained by observations, not a measurement. A cell averages over terrain, coast and "
        "city, so local extremes are smoothed. Wind is given as components."
    ),
)

NO_DATA = {
    "outside_record": "No data: {dates} starts before MERRA-2's record, which begins on {start}.",
    "not_published_yet": (
        "No data yet: MERRA-2 for {dates} is not published. Each month is published as a whole, 2 to 4 weeks after it ends."
    ),
    "gap": "No data: MERRA-2 has no files for {dates}, although that month should be published by now.",
    "no_cell": "No data: no MERRA-2 grid cell touches {area}.",
    "too_little_valid": "No data: {variable} from MERRA-2 has no values over {area} for {dates}.",
}


class GetDataParams(Params):
    variable: Literal[tuple(SOURCES)] = Field(  # type: ignore[valid-type]
        description="The weather variable. For wind speed or direction, retrieve eastward_wind and northward_wind.",
    )
    area: Annotated[str, handle_param("polygons")]
    dates: date | DateSpan | DateList = Field(description="UTC days: one date, a start and end, or a list.")
    date_role: Role
    confirmed: bool = Field(default=False, description="Set only from the user's answer to a size question.")

    @model_validator(mode="after")
    def _dates_fit_role(self) -> Self:
        if self.date_role == "range" and not isinstance(self.dates, DateSpan):
            raise ValueError("a range role takes a start and end")
        if self.date_role == "subject" and isinstance(self.dates, list):
            raise ValueError("a subject role takes one date or a range")
        return self


# ── begin ──────────────────────────────────────────────────────────────────


def _reading_bounds(bounds: Sequence[float]) -> list[float]:
    """The area's box widened by one cell each way, so the cells around a small area are always retrieved."""
    west, south, east, north = bounds
    # The easternmost cell is centred at 179.375, so beside 180 degrees one more cell keeps two columns to read the spacing from.
    if east + LON_STEP > 180.0:
        west -= LON_STEP
    return [max(-180.0, west - LON_STEP), max(-90.0, south - LAT_STEP), min(180.0, east + LON_STEP), min(90.0, north + LAT_STEP)]


def _subset_bytes(bounds: Sequence[float], days: int, fields: int) -> int:
    """The uncompressed size of what is retrieved. The service's own estimate counts whole global files
    of about 400 MB a day, of which only this subset is delivered."""
    west, south, east, north = bounds
    rows = math.ceil((north - south) / LAT_STEP) + 1
    columns = math.ceil((east - west) / LON_STEP) + 1
    return rows * columns * 24 * 4 * days * fields


def _spans(dates: RequestDates) -> list[tuple[date, date]]:
    """The days of each job: one per listed date, or a range cut into parts of at most ``MAX_JOB_DAYS``."""
    if dates.kind != "range":
        return [(day, day) for day in dates.listed]
    spans, start = [], dates.start
    while start <= dates.end:
        end = min(dates.end, start + timedelta(days=MAX_JOB_DAYS - 1))
        spans.append((start, end))
        start = end + timedelta(days=1)
    return spans


def _month_end(day: date) -> date:
    return (day.replace(day=1) + timedelta(days=32)).replace(day=1) - timedelta(days=1)


async def _newest_published(call: Call[Any], dataset: str, aoi: str) -> str | None:
    """The last day of the newest published month, looking back three months."""
    day = call.today
    for _ in range(3):
        day = day.replace(day=1) - timedelta(days=1)
        if await count_granules(call, dataset, aoi, span_time_range(day, day)):
            return day.isoformat()
    return None


def _no_data(
    situation: str, *, product: str, values: Mapping[str, JsonValue] | None = None, notes: tuple[str, ...] = (), **facts: str,
) -> CapabilityResult:
    recorded = "too_little_valid" if situation == "no_cell" else situation
    return CapabilityResult(
        status="insufficient_evidence", reason=NO_DATA[situation].format(**facts), product=product,
        values={"situation": recorded, **(values or {})}, disclosures=(_source_line(product), *notes),
    )


def _source_line(product: str) -> str:
    return (
        f"Source: {PRODUCT} ({load_registry()[product].short_name}), a reanalysis: the values are modelled with "
        "observations as input, not measured."
    )


async def _begin(call: Call[GetDataParams]) -> JobRef | CapabilityResult:
    p = call.params
    source = SOURCES[p.variable]
    key, cfg = source.product, load_registry()[source.product]
    area = area_facts(call.handle("area"), call=call)
    dates = RequestDates.of(p.dates)
    if cfg.record_start is not None and dates.start < cfg.record_start:
        return _no_data("outside_record", product=key, dates=dates.text(), start=cfg.record_start.isoformat())
    if dates.kind == "range" and (dates.end - dates.start).days >= MAX_RANGE_DAYS:
        raise StepFailure(
            FailureCategory.REQUEST_TOO_LARGE,
            f"{call.capability.name} takes a range of up to {MAX_RANGE_DAYS} days; narrow the dates.",
        )

    dataset = await find_dataset(call, key, cfg)
    bounds = _reading_bounds(area.bounds)
    aoi = await define_aoi(call, bounds)
    kept: list[tuple[date, date]] = []
    dropped: list[str] = []
    days = 0
    for start, end in _spans(dates):
        found = await count_granules(call, dataset, aoi, span_time_range(start, end)) if start <= call.today else 0
        if found:
            kept.append((start, end))
            days += found
        elif dates.kind != "range":
            dropped.append(start.isoformat())
    if not kept:
        waiting = _month_end(dates.end) + PUBLISHED_AFTER_MONTH >= call.today
        values: dict[str, JsonValue] = {}
        if waiting:
            values["newest_published"] = await _newest_published(call, dataset, aoi)
        elif p.date_role == "subject":
            values["nearest_dates"] = list[JsonValue](await nearest_with_data(call, dataset, aoi, dates, "daily"))
        if p.date_role == "comparison":
            values["dropped_dates"] = list[JsonValue](dropped)
        return _no_data("not_published_yet" if waiting else "gap", product=key, values=values, dates=dates.text())

    size, limits = _subset_bytes(bounds, days, len(source.fields)), call.limits
    decision = size_gate(size, soft=limits.retrieval_soft_bytes, hard=limits.retrieval_hard_bytes, confirmed=p.confirmed)
    if decision != "proceed":
        what = f"The retrieval of {p.variable} from {PRODUCT} over {short(area.name, _NAME_CHARS)} for {dates.text()} is about {size / 1e6:,.0f} MB"
        if decision == "refuse":
            raise StepFailure(
                FailureCategory.REQUEST_TOO_LARGE,
                f"{what}, above the {limits.retrieval_hard_bytes / 1e6:,.0f} MB limit; narrow the area or the dates.",
            )
        prompt = f"{what}, above the {limits.retrieval_soft_bytes / 1e6:,.0f} MB soft limit. Confirm to go ahead, or narrow the area or the dates."
        return CapabilityResult(
            status="needs_input", question=Question(kind="pick_one", prompt=short(prompt, 500), options=("confirm", "narrow")),
            product=key, values={"estimated_bytes": size, "soft_limit_bytes": limits.retrieval_soft_bytes},
            disclosures=(_source_line(key),),
        )

    jobs: list[JsonValue] = []
    for start, end in kept:
        request: dict[str, Any] = {
            "dataset_handle": dataset, "aoi_handle": aoi, "time_range": span_time_range(start, end),
            "variables": list(source.fields), "output_format": None,
        }
        submitted = await call.earthdata.call(
            "retrieve_subset", request, idempotency_key=call.idempotency_key("retrieve_subset", request),
        )
        job = submitted.get("job_handle")
        if not isinstance(job, str) or not job:
            raise StepFailure(
                FailureCategory.INTERNAL_ERROR,
                f"{call.capability.name}: the data service returned no job handle for the submitted retrieval.",
            )
        jobs.append({"job": job, "start": start.isoformat(), "end": end.isoformat()})
    call.progress(f"Submitted {counted(len(jobs), 'retrieval')} of {PRODUCT}")
    return {"product": key, "dataset": dataset, "aoi": aoi, "jobs": jobs, "dropped": list[JsonValue](dropped), "estimated_bytes": size}


# ── complete ───────────────────────────────────────────────────────────────


def _check_units(call: Call[Any], source: _Source, grids: Mapping[str, MaskedGrid]) -> None:
    """Refuse a file whose unit is not the one the conversion starts from. A file naming none is read
    in the unit NASA's catalogue gives."""
    for name, grid in grids.items():
        found = " ".join(str(grid.data.attrs.get("units") or "").split())
        if found and found != source.fields[name]:
            raise StepFailure(
                FailureCategory.INTERNAL_ERROR,
                f"{call.capability.name}: {name} arrived in {short(found, 40)}, not {source.fields[name]}, so it was not converted.",
            )


def _converted(grids: Mapping[str, MaskedGrid], source: _Source, key: str) -> MaskedGrid:
    """The fields of one retrieval as the shared variable, named and in its unit."""
    first = next(iter(grids.values()))
    data = source.convert({name: grid.data.astype("float64") for name, grid in grids.items()}).astype("float32").load()
    data.name = key
    data.attrs = {"units": VARIABLES[key].unit, "long_name": VARIABLES[key].name}
    return replace(first, data=data, masking={**first.masking, "variable": source.names})


def _with_spacing(data: xr.DataArray) -> xr.DataArray:
    """The grid with an empty neighbour beside an axis of one cell, so a map can tell how large the cell is."""
    wider = {}
    for axis, step, limit in (("lat", LAT_STEP, 90.0), ("lon", LON_STEP, 180.0)):
        if data.sizes[axis] == 1:
            at = float(data[axis].values[0])
            wider[axis] = [at, at + step] if at + step <= limit else [at - step, at]
    return data.reindex(wider) if wider else data


def _cell_line(area: AreaFacts, grid: MaskedGrid) -> str:
    latitude = (area.bounds[1] + area.bounds[3]) / 2
    size = f"0.5 by 0.625 degrees (about 56 by {69.5 * math.cos(math.radians(latitude)):.0f} km here)"
    cells = counted(grid.region_cells, "cell")
    if grid.masking.get("region") == "boundary_cells":
        return f"MERRA-2 cells are {size}. The area is smaller than that and holds no cell centre, so the values are those of the {cells} it touches."
    return f"MERRA-2 cells are {size}; the area holds the centres of {cells}."


async def _complete(call: Call[GetDataParams], job: JobRef) -> CapabilityResult:
    p = call.params
    source, variable = SOURCES[p.variable], VARIABLES[p.variable]
    area = area_facts(call.handle("area"), call=call)
    area_name = short(area.name, _NAME_CHARS)
    dates = RequestDates.of(p.dates)
    key = str(job["product"])
    ready = await wait_for_jobs(call, job, key)

    region = area.region()
    records: list[HandleRecord] = []
    grids: list[MaskedGrid] = []
    starts: list[str] = []
    for entry in job_entries(job):
        start, end = date.fromisoformat(str(entry["start"])), date.fromisoformat(str(entry["end"]))
        raw = Descriptor(
            summary=short(f"MERRA-2 {source.names} as published, over {area_name}, {start.isoformat()} to {end.isoformat()}"),
            unit=next(iter(source.fields.values())) if len(source.fields) == 1 else None, product=key,
            region={**region, "bounds": list[JsonValue](_reading_bounds(area.bounds))}, period=period_of(start, end),
            masking={"variable": next(iter(source.fields)), "quality_flag": None, "geometry": "area"},
        )
        record = await call.record_retrieval(ready[str(entry["job"])], "grid", raw)
        records.append(record)
        opened: dict[str, MaskedGrid] = {}
        for name in source.fields:
            # The service gives equal requests one handle, whose record keeps the first area; read it for this one.
            plan = raw.model_copy(update={"masking": {"variable": name, "quality_flag": None, "geometry": "area"}})
            opened[name] = await open_grid(call, record.model_copy(update={"descriptor": plan}))
        _check_units(call, source, opened)
        grids.append(await call.compute(_converted, opened, source, p.variable))
        starts.append(start.isoformat())
    grid = grids[0] if len(grids) == 1 else await call.compute(combine, grids, starts)

    left_out = job.get("dropped")
    dropped = [str(day) for day in left_out] if isinstance(left_out, list) else []
    requested = [day.isoformat() for day in dates.every_day() if day.isoformat() not in dropped]
    quality = await call.compute(quality_summary, grid, requested_days=requested)
    if not quality["valid_cells"]:
        return _no_data(
            "too_little_valid" if grid.region_cells else "no_cell", product=key, notes=(source.note,) if source.note else (),
            area=area_name, dates=dates.text(), variable=variable.name.lower(),
        )

    masking: dict[str, JsonValue] = {**grid.masking, "region_cells": grid.region_cells}
    record = await call.mint(
        "grid", await call.compute(lambda g: replace(g, data=_with_spacing(g.data)).dataset(), grid),
        Descriptor(
            summary=short(f"MERRA-2 {variable.name.lower()} over {area_name}, {dates.text()}"), quantity=variable.key,
            unit=variable.unit, product=key, region=region, period=period_of(dates.start, dates.end), masking=masking,
        ),
        parents=(area.id, *dict.fromkeys(r.id for r in records)),
    )

    disclosures = [
        _source_line(key),
        _cell_line(area, grid),
        "Each value is the average over one UTC hour, stamped at its half hour.",
        "MERRA-2 publishes no quality flags, so no quality screening was applied.",
    ]
    if source.note:
        disclosures.append(source.note)
    if dropped:
        listed = ", ".join(dropped[:_LISTED]) + (", and more" if len(dropped) > _LISTED else "")
        disclosures.append(f"{len(dropped)} of the requested days had no data and were left out: {listed}.")
    if quality["missing_days"]:
        disclosures.append(
            f"{quality['days_with_data']} of {quality['days_requested']} days had data; the others are missing and are not filled."
        )
    values: dict[str, JsonValue] = {
        "area_name": area_name,
        "period_text": dates.text(),
        "date_role": p.date_role,
        "variable_name": variable.name.lower(),
        "source_variable": source.names,
        "conversion": source.how,
        "masking": {k: masking.get(k) for k in ("variable", "quality_flag", "qa_status", "region")},
    }
    if dropped:
        values["dropped_dates"] = list[JsonValue](dropped)
    if dates.kind != "date":
        values["days_without_valid_data"] = quality["missing_days"]
    summary: dict[str, JsonValue] = {
        "variable": variable.key,
        "area": area_name,
        "period": {"start": dates.start.isoformat(), "end": dates.end.isoformat()},
        "hours": int(grid.data.sizes.get("time", 1)),
        "cells": grid.region_cells,
    }
    return call.done(record, quality=quality, summary=summary, values=values, disclosures=tuple(disclosures))


get_data = Capability(
    name="sources.merra2.get_data",
    description="Retrieve one weather variable from NASA's MERRA-2 reanalysis over an area for dates, as an hourly grid handle.",
    params=GetDataParams,
    output_kind="grid",
    label="Retrieving MERRA-2 weather",
    method=(
        "Hourly {variable_name} from NASA's MERRA-2 reanalysis ({source_variable}) was retrieved over {area_name} for "
        "{period_text}, cut to the area's grid cells and {conversion}."
    ),
    retrieves=True,
    retry_safe=True,
    connector=CONNECTOR,
    begin=_begin,
    complete=_complete,
)

CAPABILITIES: tuple[Capability[Any], ...] = (get_data,)
