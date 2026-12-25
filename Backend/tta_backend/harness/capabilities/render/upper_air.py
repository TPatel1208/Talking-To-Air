"""``render.upper_air_map``: the 850 hPa weather at one time, as a chart of temperature, heights and wind.

The payload is a ``heatmap`` of temperature whose ``overlays`` also hold
``contours`` (height lines as GeoJSON, each with its ``level``), ``barbs``
(places with a speed in knots and the direction the wind blows from) and
``marks`` (highs, lows and the marked place). ``valid_time`` is the time
drawn. Nothing is drawn where the pressure level lies below ground.
"""
from __future__ import annotations

import datetime
import math
from dataclasses import dataclass
from typing import Annotated, Any

import numpy as np
import pandas as pd
import xarray as xr
from pydantic import Field, JsonValue

from tta_backend.domain.analysis.checks import grid_mismatch
from tta_backend.domain.charts import upper_air as chart
from tta_backend.domain.charts.colormaps import resolve
from tta_backend.harness.capabilities.call import Call
from tta_backend.harness.capabilities.common import col_info_for, region_name, region_title
from tta_backend.harness.capabilities.definition import Capability, Params, handle_param
from tta_backend.harness.capabilities.grids import open_grid_param
from tta_backend.harness.capabilities.render.common import (
    chart_summary,
    day_label,
    points_layer,
    refuse,
    region_of,
    sources,
    store_and_emit,
)
from tta_backend.harness.capabilities.render.group import GROUP
from tta_backend.harness.capabilities.render.maps import NO_VALID, build_heatmap
from tta_backend.harness.capabilities.result import CapabilityResult
from tta_backend.harness.capabilities.sources.areas import area_facts
from tta_backend.harness.handles.model import HandleRecord
from tta_backend.harness.run_context import Artifacts

__all__ = ["CAPABILITIES", "GROUP", "render_upper_air_map"]

LEVEL_HPA = 850.0
QUANTITIES = {
    "temperature": "temperature_850hpa", "height": "height_850hpa", "eastward": "eastward_wind_850hpa",
    "northward": "northward_wind_850hpa", "surface_pressure": "surface_pressure",
}
# The wind and temperature given for a place are means over the cells this close to its centre.
PLACE_RADIUS_KM = 50.0

CONTOURS = (
    f"Height contours are every {chart.CONTOUR_INTERVAL_M:g} m, drawn from heights smoothed over about "
    f"{chart.SMOOTHING_KM:g} km, so small features are left out."
)
BARBS = (
    "Each wind barb is the mean wind of the model cells around it, in knots: a half line is 5, a full line 10 and a "
    "triangle 50. The staff points to where the wind comes from."
)
CENTRES = (
    f"H and L were placed by a fixed rule, where the smoothed height is at least {chart.HIGH_MIN_M:g} m above, or "
    f"{chart.LOW_MIN_M:g} m below, everything {chart.CENTRE_RADIUS_KM:g} km away; an analyst may place them differently."
)
HIGH_AT_EDGE = "The greatest height is at the edge of the mapped data, so a high's centre may lie beyond it."
BLANKED = "Blank areas are where the ground is higher than the 850 hPa level, or outside the data."
NOT_BLANKED = "No surface pressure was given, so values below ground, over high terrain, may be drawn."


class UpperAirParams(Params):
    temperature: Annotated[str, handle_param("grid")] = Field(description="A temperature_850hpa grid.")
    height: Annotated[str, handle_param("grid")] = Field(description="A height_850hpa grid.")
    eastward: Annotated[str, handle_param("grid")] = Field(description="An eastward_wind_850hpa grid.")
    northward: Annotated[str, handle_param("grid")] = Field(description="A northward_wind_850hpa grid.")
    surface_pressure: Annotated[str | None, handle_param("grid")] = Field(
        default=None, description="A surface_pressure grid, used to blank ground above the 850 hPa level.",
    )
    time: datetime.datetime | None = Field(
        default=None, description="The UTC time to draw, when the grids hold several; the nearest within an hour is used.",
    )
    place: Annotated[str | None, handle_param("polygons")] = Field(
        default=None, description="An area handle, such as a monitor's city, marked with a star; its wind is reported.",
    )
    points: Annotated[str | None, handle_param("points")] = Field(
        default=None, description="Optional points handle, such as fire detections or monitors.",
    )
    title: str | None = Field(default=None, max_length=200, description="Made from the area and time when left out.")


@dataclass(frozen=True)
class _Fields:
    """The fields at one time, on one grid with ascending axes, NaN below ground."""

    temperature: xr.DataArray
    height: chart.Field
    eastward: chart.Field
    northward: chart.Field


def _utc(value: Any) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def _at_time(call: Call[UpperAirParams], param: str, data: xr.DataArray) -> tuple[xr.DataArray, pd.Timestamp | None]:
    """The field at the time to draw, and that time; None for a grid with no time axis."""
    extra = [str(d) for d in data.dims if d not in ("time", "lat", "lon")]
    if extra:
        raise refuse(call, "wrong_dims", param=param, dims=", ".join(str(d) for d in data.dims))
    if "time" not in data.dims:
        return data, _utc(data["time"].values) if "time" in data.coords else None
    times = [_utc(t) for t in data["time"].values]
    wanted = call.params.time
    if wanted is None:
        if len(times) != 1:
            raise refuse(call, "choose_time", param=param, count=len(times))
        return data.isel(time=0), times[0]
    apart = [abs(t - _utc(wanted)) for t in times]
    nearest = int(np.argmin(np.array([a.total_seconds() for a in apart])))
    if apart[nearest] > pd.Timedelta(hours=1):
        raise refuse(call, "no_such_time", param=param, time=f"{_utc(wanted):%Y-%m-%d %H:%M} UTC")
    return data.isel(time=nearest), times[nearest]


def _family(record: HandleRecord) -> str:
    """The source a product belongs to; MERRA-2 has one product per NASA collection."""
    product = record.descriptor.product or "unnamed"
    return "MERRA2" if product.upper().startswith("MERRA2") else product


def _when(stamp: pd.Timestamp | None, record: HandleRecord) -> str:
    if stamp is not None:
        return f"{stamp:%Y-%m-%d %H:%M} UTC"
    period = record.descriptor.period
    return "no recorded time" if period is None else f"{period.start} to {period.end}"


async def _open(call: Call[UpperAirParams]) -> tuple[dict[str, xr.DataArray], pd.Timestamp | None, dict[str, Any], float | None]:
    """Every field at the one time, loaded and checked to belong together; the time; and how temperature was masked."""
    names = [name for name in QUANTITIES if getattr(call.params, name) is not None]
    records = {name: call.handle(name) for name in names}
    for name, record in records.items():
        if record.descriptor.quantity != QUANTITIES[name]:
            raise refuse(
                call, "wrong_quantity", param=name, wanted=QUANTITIES[name],
                found=record.descriptor.quantity or "an unnamed quantity",
            )
    products = sorted({_family(record) for record in records.values()})
    if len(products) > 1:
        raise refuse(call, "several_sources", products=", ".join(products))

    fields: dict[str, xr.DataArray] = {}
    masking: dict[str, Any] = {}
    area: float | None = None
    drawn: tuple[pd.Timestamp | None, str] | None = None
    for name in names:
        grid = await open_grid_param(call, name)
        field, stamp = _at_time(call, name, grid.data)
        when = _when(stamp, records[name])
        if drawn is None:
            drawn = (stamp, when)
        elif when != drawn[1]:
            raise refuse(call, "times_differ", param=name, found=when, wanted=drawn[1])
        field = field.reset_coords(drop=True)
        fields[name] = (await call.compute(field.load)).transpose("lat", "lon").sortby(["lat", "lon"])
        if name == "temperature":
            masking, area = dict(grid.masking), grid.region_area
    height = fields["height"]
    for name, field in fields.items():
        if field.shape != height.shape or grid_mismatch(
            field["lat"].values, field["lon"].values, height["lat"].values, height["lon"].values,
        ) is not None:
            raise refuse(call, "grids_differ", param=name)
    assert drawn is not None
    return fields, drawn[0], masking, area


def _above_ground(fields: dict[str, xr.DataArray]) -> _Fields:
    height = fields["height"]
    air = np.isfinite(height.values)
    if "surface_pressure" in fields:
        air &= fields["surface_pressure"].values >= LEVEL_HPA
    lats, lons = height["lat"].values.astype("float64"), height["lon"].values.astype("float64")

    def kept(name: str) -> chart.Field:
        return chart.Field(lats, lons, np.where(air, fields[name].values, np.nan))

    temperature = fields["temperature"]
    shown = temperature.copy(data=np.where(air, temperature.values, np.nan))
    return _Fields(shown, kept("height"), kept("eastward"), kept("northward"))


def position(lat: float, lon: float) -> str:
    return f"{abs(lat):.1f}°{'N' if lat >= 0 else 'S'}, {abs(lon):.1f}°{'E' if lon >= 0 else 'W'}"


_POINTS = ("north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest")


def _wind_text(east: float, north: float) -> str:
    speed = math.hypot(east, north) * chart.KNOTS
    if speed < 2.5:
        return "calm (under 2.5 kt)"
    direction = math.degrees(math.atan2(-east, -north)) % 360
    return f"{speed:.0f} kt from the {_POINTS[round(direction / 45) % 8]} ({direction:.0f}°)"


def _near(field: chart.Field, lat: float, lon: float) -> float | None:
    """The mean of the cells within PLACE_RADIUS_KM, or None when under half of them hold a value."""
    down = (field.lats[:, None] - lat) * chart.KM_PER_DEGREE
    across = (field.lons[None, :] - lon) * chart.KM_PER_DEGREE * math.cos(math.radians(lat))
    values = field.values[np.hypot(down, across) <= PLACE_RADIUS_KM]
    valid = values[np.isfinite(values)]
    return float(valid.mean()) if valid.size and valid.size * 2 >= values.size else None


def _place(fields: _Fields, bounds: tuple[float, float, float, float], name: str) -> tuple[dict[str, Any], dict[str, JsonValue]]:
    """The place's mark, and the weather over its centre."""
    lon, lat = (bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2
    mark = {"kind": "place", "lat": round(lat, 4), "lon": round(lon, 4), "label": name}
    found: dict[str, JsonValue] = {}
    east, north = _near(fields.eastward, lat, lon), _near(fields.northward, lat, lon)
    if east is not None and north is not None:
        found["place_wind"] = _wind_text(east, north)
    temperature = fields.temperature
    warm = _near(chart.Field(fields.height.lats, fields.height.lons, temperature.values), lat, lon)
    if warm is not None:
        found["place_temperature"] = round(warm, 1)
    return mark, found


def _short(name: str) -> str:
    """A place's name for the chart: the first part of a geocoder's full address."""
    return name if len(name) <= 40 else name.split(",")[0]


def _listed(centres: list[dict[str, Any]], kind: str) -> str:
    return "; ".join(f"{c['value']} m near {position(c['lat'], c['lon'])}" for c in centres if c["kind"] == kind) or "none found"


def _greatest(heights: chart.Field) -> tuple[str, bool] | None:
    """The greatest smoothed height and where it is, and whether that is beside cells with no values."""
    values = heights.values
    if not np.isfinite(values).any():
        return None
    row, col = np.unravel_index(int(np.nanargmax(values)), values.shape)
    around = values[max(row - 2, 0) : row + 3, max(col - 2, 0) : col + 3]
    where = position(float(heights.lats[row]), float(heights.lons[col]))
    return f"{values[row, col]:.0f} m near {where}", around.size < 25 or not bool(np.isfinite(around).all())


def _build(
    fields: _Fields, *, title: str, record: HandleRecord, handles: list[str], masking: dict[str, Any],
    artifacts: Artifacts, region_area: float | None,
) -> tuple[dict[str, Any], list[dict[str, Any]], tuple[str, bool] | None] | None:
    payload = build_heatmap(
        fields.temperature, style="sequential", colormap=resolve(QUANTITIES["temperature"]), value_range=None, scale=None,
        title=title, place=region_name(record), title_place=region_title(record), col_info=col_info_for(record),
        masking=masking, handles=handles, region=region_of(record), artifacts=artifacts, region_area=region_area,
    )
    if payload is None:
        return None
    heights = chart.smoothed(fields.height)
    centres = chart.centres(heights)
    payload["overlays"] = {
        "contours": {
            "quantity": QUANTITIES["height"], "unit": "m", "interval": chart.CONTOUR_INTERVAL_M,
            "geojson": chart.contour_lines(heights),
        },
        "barbs": {"unit": "kt", "points": chart.wind_barbs(fields.eastward, fields.northward)},
        "marks": list(centres),
    }
    return payload, centres, _greatest(heights)


async def _render_upper_air_map(call: Call[UpperAirParams]) -> CapabilityResult:
    p = call.params
    opened, stamp, masking, region_area = await _open(call)
    record = call.handle("temperature")
    fields = await call.compute(_above_ground, opened)
    when = f"{day_label(stamp.date())}, {stamp:%H:%M} UTC" if stamp is not None else None
    title = p.title or ", ".join(
        part for part in (f"850 hPa temperature, height and wind over {region_title(record)}", when) if part
    )
    built = await call.compute(
        _build, fields, title=title, record=record, handles=list(call.input_ids()), masking=masking,
        artifacts=call.env.context.artifacts, region_area=region_area,
    )
    if built is None:
        return CapabilityResult(status="insufficient_evidence", reason=NO_VALID, values={"situation": "too_little_valid"})
    payload, centres, greatest = built
    if stamp is not None:
        payload["valid_time"] = f"{stamp:%Y-%m-%dT%H:%M}Z"

    disclosures = [CONTOURS, BARBS, BLANKED if p.surface_pressure is not None else NOT_BLANKED]
    if centres:
        disclosures.append(CENTRES)
    values: dict[str, JsonValue] = {"highs": _listed(centres, "high"), "lows": _listed(centres, "low")}
    if when is not None:
        values["valid_time"] = when
    if greatest is not None:
        values["greatest_height"], at_edge = greatest
        if at_edge:
            disclosures.append(HIGH_AT_EDGE)
    if p.place is not None:
        area = area_facts(call.handle("place"), call=call, param="place")
        mark, found = _place(fields, area.bounds, _short(area.label or area.name))
        payload["overlays"]["marks"].append(mark)
        values |= found
    if p.points is not None:
        layer, notes = points_layer(call.handle("points"), await call.open("points"), fire_color="time")
        payload["overlays"]["points"] = layer
        values["overlay_points"] = len(layer["points"])
        disclosures.extend(notes)
    grids = [call.handle(name) for name in QUANTITIES if getattr(p, name) is not None]
    payload["provenance"]["sources"] = sources((*grids, *call.handles("points")))

    ref = await store_and_emit(call, payload)
    return call.done(
        charts=(ref.id,), summary={**chart_summary(payload), **values}, values=values, disclosures=tuple(disclosures),
    )


render_upper_air_map = Capability(
    name="render.upper_air_map",
    description=(
        "Draw the 850 hPa weather at one time from grids of temperature, height and wind: temperature in colour, height "
        "contours, wind barbs, highs and lows, and optionally a marked place and points such as fires."
    ),
    params=UpperAirParams,
    output_kind=None,
    label="Drawing an 850 hPa weather chart",
    method=(
        "850 hPa temperature, height contours and wind barbs were drawn as one chart ({summary.title}), with highs and "
        "lows placed by a fixed rule on the smoothed heights."
    ),
    retrieves=False,
    retry_safe=True,
    run=_render_upper_air_map,
)

CAPABILITIES = (render_upper_air_map,)
