"""EPA EMBER modelled daily ozone, and the part of it the model gives to wildland fires.

Both capabilities read the public archive in ``domain.smoke.ember`` and need no
connector. A fire impact is the modelled ozone with all fires minus the ozone of
a run without them. A map is a daily grid masked to its area; the table has one
row per place and day.
"""
from __future__ import annotations

import datetime
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import Annotated, Any, Literal, Self

import httpx
import numpy as np
import pandas as pd
import xarray as xr
from pydantic import Field, JsonValue, model_validator
from shapely import make_valid
from shapely.geometry import box as box_geometry
from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry

from tta_backend.domain.masking.geometry import geometry_mask
from tta_backend.domain.smoke import ember as archive
from tta_backend.harness.capabilities import failures
from tta_backend.harness.capabilities.call import Call
from tta_backend.harness.capabilities.common import counted, number, region_name
from tta_backend.harness.capabilities.definition import Capability, Params, handle_param
from tta_backend.harness.capabilities.registry import Group
from tta_backend.harness.capabilities.result import CapabilityResult
from tta_backend.harness.capabilities.sources.areas import AreaFacts, area_facts, area_geometry, monitors_region
from tta_backend.harness.handles.model import Descriptor, Period
from tta_backend.harness.trace import FailureCategory

_F = FailureCategory

PRODUCT = "EPA EMBER"
UNIT = "ppb"

GRID_STEP = 0.1
# How far a map reaching out to monitors goes past the outermost, in degrees: about one model cell.
MONITOR_MARGIN = 0.3
# The box around the model's grid, as west, south, east, north.
DOMAIN_BOX = (-144.4, 11.5, -45.9, 62.4)

MAX_DAYS = 31
MAX_PLACES = 200
MAX_MAP_VALUES = 12_000_000

# EPA's bands for the all-fires impact, in ppb. EPA names none from 2 up to 3.
LARGE, MODERATE, MINIMAL_BELOW = 10.0, 3.0, 2.0
Band = Literal["large", "moderate", "between", "minimal"]
COLUMNS = (
    "date", "site_id", "name", "lat", "lon", "modelled_ozone", "fire_ozone", "foreign_fire_ozone", "band",
)

# A negative impact smaller than this is the model's own noise and needs no explaining.
NEGATIVE_FROM = -0.05

Quantity = Literal["all_fires", "foreign_fires", "modelled_ozone"]


@dataclass(frozen=True)
class _Layer:
    """What a map shows: the quantity recorded, its wording, and the run taken away from the base run."""

    quantity: str
    name: str
    without: str | None = None


LAYERS: dict[Quantity, _Layer] = {
    "all_fires": _Layer("fire_ozone_impact", "modelled fire impact on ozone", "no_fires"),
    "foreign_fires": _Layer("foreign_fire_ozone_impact", "modelled foreign fire impact on ozone", "no_foreign_fires"),
    "modelled_ozone": _Layer("modelled_ozone", "modelled ozone with fires"),
}

COVERS = "EMBER covers April 11 to September 30 of 2021 to 2025, except September 30, 2023"
MODEL = (
    "EPA EMBER values are daily maximum 8-hour ozone from an air quality model with 36 km cells, not measurements."
)
SCREENING = (
    "Fire impacts are screening-level estimates: modelled ozone with fires minus modelled ozone without them. They do "
    "not settle on their own whether fires caused a high reading."
)
BANDS = (
    "EPA's bands for the all-fires impact: large at 10 ppb or more, moderate from 3 up to 10, minimal below 2. EPA names "
    "no band from 2 up to 3, shown here as between."
)
NEGATIVE = "A negative impact means the model has less ozone with the fires than without them."
FOREIGN = "The foreign part counts Canadian and Mexican fires."
FOREIGN_2023 = "In 2023 the foreign part counts Canadian fires only, not Mexican ones."
FOREIGN_WITH_2023 = "The foreign part counts Canadian and Mexican fires, but in 2023 Canadian fires only."
REGRIDDED = (
    f"The model's 36 km cells were drawn on a {GRID_STEP:g} degree latitude-longitude grid, so neighbouring cells repeat "
    "a model cell."
)
CELL = "Each place takes the value of the 36 km model cell it lies in, so places in one cell share values."
CELL_SHARED = (
    "Each place takes the value of the 36 km model cell it lies in. These share a cell, so their modelled values are the "
    "same: {groups}."
)
# Past this many places, those sharing a cell are not named.
MAX_SHARED_NAMED = 20
UNCOVERED = "EMBER has no data for {days}, so the fire effect then is unknown. " + COVERS + "."
UNCOVERED_ALL = (
    "EPA EMBER has no data for {days}, so whether fires affected ozone then is unknown; this is not a finding of no fire "
    "effect. " + COVERS + "."
)
PARTIAL = "Some of the area has no model value on {days}, which was left out."
MISSING = "{n} of {total} rows have no model value for a fire impact, so they have no band."
NO_VALUES = "EPA EMBER holds no usable values for {place} on {days}, so the fire effect is unknown."
PLACES_OUTSIDE = "Places outside the EMBER grid were left out: {names}."
ALL_OUTSIDE = (
    "None of the places lies on the EMBER grid, which covers the continental US and nearby areas, so the fire effect "
    "there is unknown."
)
PARTLY_OUTSIDE = "{percent} of the area lies outside the EMBER grid and holds no values."
SMALL_AREA = "The area is smaller than a grid cell, so every cell it touches was kept."

BAD_AREA = (_F.BAD_INPUT, "{name} could not read the footprint of the area handle.")
OUTSIDE = (
    _F.BAD_INPUT,
    "{name}: the area is outside the EMBER grid, which covers the continental US and nearby areas, but not Alaska, "
    "Hawaii or Puerto Rico.",
)
NO_POINTS = (_F.BAD_INPUT, "{name}: the points handle lists no places with coordinates.")
TOO_MANY_DAYS = (_F.REQUEST_TOO_LARGE, "{name} covers at most {limit} days; narrow the dates.")
TOO_MANY_PLACES = (_F.REQUEST_TOO_LARGE, "{name} takes at most {limit} places; {n} were given.")
TOO_LARGE = (
    _F.REQUEST_TOO_LARGE,
    "{name}: this area is too large for {days} days in one call; ask for at most {allowed} days, or a smaller area.",
)
UNAVAILABLE = (_F.SOURCE_UNAVAILABLE, "{name} could not reach EPA's EMBER archive, or it answered too slowly; try again later.")
UNREADABLE = (_F.INTERNAL_ERROR, "{name} could not read the EMBER archive's data, so the fire effect is unknown.")

GROUP = Group(
    name="sources.ember",
    description="Modelled daily ozone, and the part from wildland fires, from EPA's EMBER (2021 to 2025, April 11 to September 30).",
    notes=(
        "EMBER is a model: a fire impact is ozone with fires minus ozone without them, in ppb, as daily maximum 8-hour "
        f"values. {COVERS}. Days are local calendar days, matching AQS days. No connector is needed.\n"
        f"fire_ozone_map gives a daily grid over an area handle; at_monitors gives a table with a row per place and day, "
        f"with EPA's band for the all-fires impact. Each takes at most {MAX_DAYS} days. For one day leave end out.\n"
        "Uncovered days are unknown, never no fire effect. Results are screening level: say what the model estimates, never "
        "that fires caused a reading, and never subtract an impact from a measured value."
    ),
)


class _Days(Params):
    start: datetime.date
    end: datetime.date | None = Field(default=None, description=f"Included; at most {MAX_DAYS} days. Leave out for one day.")

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.end is not None and self.end < self.start:
            raise ValueError("start must be on or before end")
        return self


class FireOzoneMapParams(_Days):
    area: Annotated[str, handle_param("polygons")] = Field(description="The area handle to map.")
    monitors: Annotated[str | None, handle_param("points")] = Field(
        default=None,
        description="Optional points handle; the map then covers a box holding the area and these monitors, for a small area.",
    )
    quantity: Quantity = Field(
        default="all_fires",
        description="all_fires or foreign_fires for the ozone from those fires; modelled_ozone for the total with fires.",
    )


class AtMonitorsParams(_Days):
    points: Annotated[str, handle_param("points")] = Field(description="A points handle, such as monitors.")


# shared


def band(ppb: float | None) -> Band | None:
    """EPA's band for an all-fires impact, or None when there is no value.

    It goes by the value to one decimal, as tables show it, so the two always agree."""
    if ppb is None or not np.isfinite(ppb):
        return None
    ppb = float(np.round(ppb, 1))
    if ppb >= LARGE:
        return "large"
    if ppb >= MODERATE:
        return "moderate"
    return "between" if ppb >= MINIMAL_BELOW else "minimal"


def _spans(days: Sequence[datetime.date]) -> str:
    """Ordered days as text, with neighbours joined, as ``2023-06-01 to 2023-06-03, 2023-06-09``."""
    runs: list[list[datetime.date]] = []
    for day in days:
        if runs and day - runs[-1][-1] == datetime.timedelta(days=1):
            runs[-1].append(day)
        else:
            runs.append([day])
    return ", ".join(str(run[0]) if len(run) == 1 else f"{run[0]} to {run[-1]}" for run in runs)


def _split_days(call: Call[Any]) -> tuple[list[datetime.date], list[datetime.date]]:
    """The requested days EMBER covers, and those it does not."""
    p: _Days = call.params
    total = ((p.end or p.start) - p.start).days + 1
    if total > MAX_DAYS:
        raise failures.failure(TOO_MANY_DAYS, name=call.capability.name, limit=str(MAX_DAYS))
    days = [p.start + datetime.timedelta(days=n) for n in range(total)]
    return [d for d in days if archive.covered(d)], [d for d in days if not archive.covered(d)]


async def _read(
    call: Call[Any], days: Sequence[datetime.date], runs: Sequence[str], transport: httpx.AsyncBaseTransport | None,
) -> tuple[archive.Fields, dict[str, JsonValue]]:
    call.progress(f"Reading {counted(len(days), 'day')} of EPA EMBER modelled ozone")
    try:
        fields = await archive.fetch_days(days, runs, transport=transport)
    except archive.EmberUnavailable:
        raise failures.failure(UNAVAILABLE, name=call.capability.name) from None
    except archive.EmberUnreadable:
        raise failures.failure(UNREADABLE, name=call.capability.name) from None
    return fields, {"urls": list(fields.urls), "sha256": fields.sha256}


def _impact(fields: archive.Fields, without: str) -> np.ndarray:
    impact: np.ndarray = fields.ozone["base"].astype("float64") - fields.ozone[without]
    return impact


def _foreign_line(days: Sequence[datetime.date]) -> str:
    in_2023 = {day.year == 2023 for day in days}
    if in_2023 == {True, False}:
        return FOREIGN_WITH_2023
    return FOREIGN_2023 if in_2023 == {True} else FOREIGN


def _uncovered_result(days: Sequence[datetime.date]) -> CapabilityResult:
    return CapabilityResult(
        status="insufficient_evidence", reason=UNCOVERED_ALL.format(days=_spans(days)),
        values={"uncovered_days": [day.isoformat() for day in days]},
    )


# fire_ozone_map


@dataclass(frozen=True)
class _MapPlan:
    lats: np.ndarray
    lons: np.ndarray
    mask: np.ndarray
    lat: np.ndarray  # of each cell inside the area, row by row
    cells: archive.Cells
    boundary: bool


def _axis(low: float, high: float) -> np.ndarray:
    """Cell centres at whole multiples of the step, one cell past each end, so maps of different areas line up."""
    first, last = int(np.floor(low / GRID_STEP)) - 1, int(np.ceil(high / GRID_STEP)) + 1
    return np.round(np.arange(first, last + 1) * GRID_STEP, 6)


def _plan_map(geometry: BaseGeometry, box: tuple[float, float, float, float]) -> _MapPlan:
    lats, lons = _axis(box[1], box[3]), _axis(box[0], box[2])
    template = xr.DataArray(
        np.zeros((lats.size, lons.size), dtype="uint8"), coords={"lat": lats, "lon": lons}, dims=("lat", "lon"),
    )
    masked = geometry_mask(template, geometry)
    mask = np.asarray(masked.values)
    rows, cols = np.nonzero(mask)
    cells = archive.nearest_cells(lats[rows], lons[cols])
    return _MapPlan(lats, lons, mask, lats[rows], cells, masked.attrs.get("region_type") == "boundary_cells")


def _clipped(bounds: tuple[float, float, float, float]) -> tuple[float, float, float, float] | None:
    """The part of ``bounds`` in the box around the model's grid, or None."""
    west, south = max(bounds[0], DOMAIN_BOX[0]), max(bounds[1], DOMAIN_BOX[1])
    east, north = min(bounds[2], DOMAIN_BOX[2]), min(bounds[3], DOMAIN_BOX[3])
    return (west, south, east, north) if west < east and south < north else None


async def _footprint(call: Call[FireOzoneMapParams]) -> tuple[AreaFacts, BaseGeometry]:
    facts = area_facts(call.handle("area"), call=call)
    try:
        geometry: BaseGeometry = shape(await area_geometry(call, "area"))
        if not geometry.is_valid:
            geometry = make_valid(geometry)
    except (ValueError, TypeError, AttributeError, KeyError):
        raise failures.failure(BAD_AREA, name=call.capability.name) from None
    if geometry.is_empty:
        raise failures.failure(BAD_AREA, name=call.capability.name)
    return facts, geometry


async def _with_monitors(
    call: Call[FireOzoneMapParams], facts: AreaFacts, geometry: BaseGeometry,
) -> tuple[AreaFacts, BaseGeometry]:
    """The area as given, or, with monitors, the box holding it and them."""
    if call.params.monitors is None:
        return facts, geometry
    places = await _places(call, "monitors")
    west, south, east, north = facts.bounds
    bounds = (
        round(max(min(west, float(places["lon"].min())) - MONITOR_MARGIN, -180.0), 5),
        round(max(min(south, float(places["lat"].min())) - MONITOR_MARGIN, -90.0), 5),
        round(min(max(east, float(places["lon"].max())) + MONITOR_MARGIN, 180.0), 5),
        round(min(max(north, float(places["lat"].max())) + MONITOR_MARGIN, 90.0), 5),
    )
    name = f"the area around {facts.label or facts.name} and its nearby monitors"
    return replace(facts, name=name, label=None, bounds=bounds), box_geometry(*bounds)


def _outside_line(geometry: BaseGeometry, box: tuple[float, float, float, float], plan: _MapPlan) -> str | None:
    """How much of the area the model's grid leaves out, when it is worth saying."""
    kept = geometry.intersection(box_geometry(*box)).area / geometry.area if geometry.area else 1.0
    outside = 1.0 - float(plan.cells.inside.mean()) * kept
    if outside < 1e-6:
        return None
    return PARTLY_OUTSIDE.format(percent="Less than 1%" if outside < 0.01 else f"About {outside:.0%}")


def _grid(quantity: str, plan: _MapPlan, days: Sequence[datetime.date], data: np.ndarray) -> xr.Dataset:
    field = np.full((len(days), *plan.mask.shape), np.nan, dtype="float32")
    field[:, plan.mask] = data
    return xr.Dataset(
        {quantity: (("time", "lat", "lon"), field, {"units": UNIT, "cadence": "daily"})},
        coords={"time": np.array(days, dtype="datetime64[ns]"), "lat": plan.lats, "lon": plan.lons},
    )


async def _fire_ozone_map(call: Call[FireOzoneMapParams], *, transport: httpx.AsyncBaseTransport | None) -> CapabilityResult:
    layer = LAYERS[call.params.quantity]
    name = call.capability.name
    days, uncovered = _split_days(call)
    facts, geometry = await _with_monitors(call, *await _footprint(call))
    box = _clipped(facts.bounds)
    if box is None:
        raise failures.failure(OUTSIDE, name=name)
    if not days:
        return _uncovered_result(uncovered)
    plan = await call.compute(_plan_map, geometry, box)
    inside = plan.cells.inside
    if not inside.any():
        raise failures.failure(OUTSIDE, name=name)
    allowed = MAX_MAP_VALUES // plan.mask.size
    if len(days) > allowed:
        raise failures.failure(TOO_LARGE, name=name, days=str(len(days)), allowed=str(max(allowed, 1)))

    fields, lineage = await _read(call, days, ("base",) if layer.without is None else ("base", layer.without), transport)
    whole = fields.ozone["base"] if layer.without is None else _impact(fields, layer.without)
    data = whole[:, plan.cells.rows, plan.cells.cols].astype("float32")
    data[:, ~inside] = np.nan
    # A day with cells missing would shift the area's mean, so it is kept only when whole.
    held = np.isfinite(data[:, inside]).all(axis=1)
    partial_days = [day for day, ok in zip(days, held, strict=True) if not ok]
    if not held.any():
        return CapabilityResult(
            status="insufficient_evidence", reason=NO_VALUES.format(place=f"all of {facts.name}", days=_spans(days)),
        )
    kept = [day for day, ok in zip(days, held, strict=True) if ok]
    data = data[held]
    grid = await call.compute(_grid, layer.quantity, plan, kept, data)
    period = _spans(kept)
    cells = int(plan.mask.sum())
    record = await call.mint(
        "grid", grid,
        Descriptor(
            summary=f"{PRODUCT} {layer.name} over {facts.label or facts.name}, {period}"[:500],
            quantity=layer.quantity, unit=UNIT, product=PRODUCT, region=facts.region(),
            period=Period(start=kept[0].isoformat(), end=kept[-1].isoformat()),
            masking={
                "variable": layer.quantity, "region": "boundary_cells" if plan.boundary else "geometry", "region_cells": cells,
            },
        ),
        parameters={**call.recorded, "lineage": lineage},
    )

    disclosures = [MODEL]
    if layer.without is not None:
        disclosures.append(SCREENING)
        if float(np.nanmin(data)) <= NEGATIVE_FROM:
            disclosures.append(NEGATIVE)
    if call.params.quantity == "foreign_fires":
        disclosures.append(_foreign_line(kept))
    disclosures.append(REGRIDDED)
    if uncovered:
        disclosures.append(UNCOVERED.format(days=_spans(uncovered)))
    if partial_days:
        disclosures.append(PARTIAL.format(days=_spans(partial_days)))
    if outside := _outside_line(geometry, box, plan):
        disclosures.append(outside)
    if plan.boundary:
        disclosures.append(SMALL_AREA)

    values = data[:, inside].astype("float64")
    weights = np.cos(np.radians(plan.lat[inside]))
    summary: dict[str, JsonValue] = {
        "quantity": layer.quantity, "days": len(kept), "first": kept[0].isoformat(), "last": kept[-1].isoformat(), "cells": cells,
        "min": number(round(float(values.min()), 2)), "max": number(round(float(values.max()), 2)),
        "mean": number(round(float((values @ weights).mean() / weights.sum()), 2)),
        "max_day": kept[int(values.max(axis=1).argmax())].isoformat(),
    }
    return call.done(
        record, summary=summary, disclosures=tuple(disclosures),
        values={
            "quantity_name": layer.name, "area_name": facts.name, "period_text": period,
            "uncovered_days": [day.isoformat() for day in uncovered],
        },
    )


# at_monitors


async def _places(call: Call[Any], param: str = "points") -> pd.DataFrame:
    frame = await call.open(param)
    found: dict[str, dict[str, Any]] = {}
    for row in frame.to_dict("records"):
        site, lat, lon = str(row.get("id") or "").strip(), number(row.get("lat")), number(row.get("lon"))
        if site and lat is not None and lon is not None:
            label = row.get("name")
            named = isinstance(label, str) and bool(label.strip())
            found.setdefault(site, {"site_id": site, "name": label if named else site, "lat": lat, "lon": lon})
    if not found:
        raise failures.failure(NO_POINTS, name=call.capability.name)
    if len(found) > MAX_PLACES:
        raise failures.failure(TOO_MANY_PLACES, name=call.capability.name, limit=str(MAX_PLACES), n=str(len(found)))
    return pd.DataFrame(list(found.values()))


def _table(places: pd.DataFrame, fields: archive.Fields, cells: archive.Cells) -> pd.DataFrame:
    """One row per place and day, by day and then in the places' order."""
    def at(values: np.ndarray) -> np.ndarray:
        picked: np.ndarray = values[:, cells.rows, cells.cols].astype("float64").ravel()
        return picked

    table = pd.concat([places] * len(fields.days), ignore_index=True)
    table.insert(0, "date", np.repeat([day.isoformat() for day in fields.days], len(places)))
    table["modelled_ozone"] = at(fields.ozone["base"])
    table["fire_ozone"] = at(_impact(fields, "no_fires"))
    table["foreign_fire_ozone"] = at(_impact(fields, "no_foreign_fires"))
    table["band"] = pd.Series([band(value) for value in table["fire_ozone"]], dtype=object)
    return table[list(COLUMNS)]


def _cell_line(places: pd.DataFrame, cells: archive.Cells) -> str:
    held: dict[tuple[int, int], list[str]] = {}
    for name, row, col in zip(places["name"], cells.rows, cells.cols, strict=True):
        held.setdefault((int(row), int(col)), []).append(str(name))
    shared = [names for names in held.values() if len(names) > 1]
    if not shared or sum(map(len, shared)) > MAX_SHARED_NAMED:
        return CELL
    return CELL_SHARED.format(groups="; ".join(", ".join(names) for names in shared))


async def _at_monitors(call: Call[AtMonitorsParams], *, transport: httpx.AsyncBaseTransport | None) -> CapabilityResult:
    days, uncovered = _split_days(call)
    places = await _places(call)
    if not days:
        return _uncovered_result(uncovered)
    inside = archive.nearest_cells(places["lat"].to_numpy(), places["lon"].to_numpy()).inside
    if not inside.any():
        return CapabilityResult(status="insufficient_evidence", reason=ALL_OUTSIDE)
    outside_names = places["name"][~inside].tolist()
    places = places[inside].reset_index(drop=True)
    cells = archive.nearest_cells(places["lat"].to_numpy(), places["lon"].to_numpy())

    fields, lineage = await _read(call, days, archive.RUNS, transport)
    table = await call.compute(_table, places, fields, cells)
    where = counted(len(places), "place")
    period = _spans(days)
    impacts = table["fire_ozone"]
    if not impacts.notna().any():
        return CapabilityResult(status="insufficient_evidence", reason=NO_VALUES.format(place=f"the {where}", days=period))
    source = call.handle("points")
    record = await call.mint(
        "table", table,
        Descriptor(
            summary=f"{PRODUCT} modelled ozone and fire impact at {where}, {period}"[:500],
            quantity=LAYERS["all_fires"].quantity, unit=UNIT, product=PRODUCT,
            region=monitors_region(places["site_id"].tolist(), source),
            period=Period(start=days[0].isoformat(), end=days[-1].isoformat()),
        ),
        parameters={**call.recorded, "lineage": lineage},
    )
    disclosures = [MODEL, SCREENING, BANDS, _foreign_line(days), _cell_line(places, cells)]
    if (table[["fire_ozone", "foreign_fire_ozone"]] <= NEGATIVE_FROM).any(axis=None):
        disclosures.append(NEGATIVE)
    if uncovered:
        disclosures.append(UNCOVERED.format(days=_spans(uncovered)))
    if outside_names:
        disclosures.append(PLACES_OUTSIDE.format(names="; ".join(outside_names)))
    if missing := int(impacts.isna().sum()):
        disclosures.append(MISSING.format(n=missing, total=len(table)))
    summary: dict[str, JsonValue] = {
        "places": len(places), "days": len(days), "max_fire_ozone": number(round(float(impacts.max()), 2)),
        "days_large": int(table.loc[table["band"] == "large", "date"].nunique()),
    }
    return call.done(
        record, summary=summary, disclosures=tuple(disclosures),
        values={
            "uncovered_days": [day.isoformat() for day in uncovered], "area_name": region_name(source), "period_text": period,
        },
    )


def make_capabilities(transport: httpx.AsyncBaseTransport | None = None) -> tuple[Capability[Any], ...]:
    """The capabilities, reading the archive through ``transport`` (tests serve it without a network)."""
    return (
        Capability(
            name="sources.ember.fire_ozone_map",
            description="Daily maps over an area of modelled ozone from wildland fires, or of total modelled ozone, from EPA's EMBER.",
            params=FireOzoneMapParams,
            output_kind="grid",
            label="Retrieving EPA EMBER modelled ozone",
            method=(
                "EPA EMBER {quantity_name} (daily maximum 8-hour, {period_text}) was drawn from 36 km model cells on a 0.1 "
                "degree grid and masked to {area_name}."
            ),
            retrieves=True,
            retry_safe=True,
            run=partial(_fire_ozone_map, transport=transport),
        ),
        Capability(
            name="sources.ember.at_monitors",
            description="Modelled daily ozone at monitors, the part from wildland fires and EPA's band for it, from EPA's EMBER.",
            params=AtMonitorsParams,
            output_kind="table",
            label="Retrieving EPA EMBER modelled ozone",
            method=(
                "EPA EMBER modelled daily maximum 8-hour ozone ({period_text}), with and without wildland fires, was read at "
                "the 36 km model cell holding each of {summary.places} place(s)."
            ),
            retrieves=True,
            retry_safe=True,
            run=partial(_at_monitors, transport=transport),
        ),
    )


CAPABILITIES: tuple[Capability[Any], ...] = make_capabilities()
fire_ozone_map, at_monitors = CAPABILITIES
