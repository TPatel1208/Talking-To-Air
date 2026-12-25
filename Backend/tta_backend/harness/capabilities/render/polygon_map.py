"""``render.polygon_map``: polygons such as smoke extent, and points such as fires, on a map with no grid.

Stored as a ``polygon_map`` chart. ``polygons`` holds one GeoJSON
FeatureCollection per input handle (``handle``, ``geojson``), ``bounds`` is
``[west, south, east, north]`` over every feature so the frontend can frame
the map, and over the region of any fires; with no features it is the region of the
points, else their own extent, or None. ``overlays.points``
carries an optional points handle the way ``render.map`` does, except that fire
detections have ``style`` "fires", a colour each and a ``legend``. No polygons
and no detections are real answers, so an empty map is drawn and says so.
"""
from __future__ import annotations

from typing import Annotated, Any

from pydantic import Field, JsonValue

from tta_backend.domain.charts.fires import QUANTITY as FIRE_QUANTITY
from tta_backend.domain.charts.fires import FireColor
from tta_backend.harness.capabilities.call import Call
from tta_backend.harness.capabilities.common import area_label
from tta_backend.harness.capabilities.definition import Capability, Params, handle_param
from tta_backend.harness.capabilities.render.common import (
    chart_summary,
    points_layer,
    refuse,
    region_of,
    sources,
    store_and_emit,
)
from tta_backend.harness.capabilities.render.group import GROUP
from tta_backend.harness.capabilities.result import CapabilityResult
from tta_backend.harness.capabilities.shapes import polygons_collection
from tta_backend.harness.handles.model import HandleRecord

__all__ = ["CAPABILITIES", "GROUP", "render_polygon_map"]

MAX_POLYGON_HANDLES = 20

NO_POLYGONS = "There are no polygons to show, so the map has none."
NO_FIRES = "There are no fire detections to show, which does not mean there were no fires."


class PolygonMapParams(Params):
    polygons: Annotated[list[str], handle_param("polygons")] = Field(
        default=[], max_length=MAX_POLYGON_HANDLES,
        description="Polygons handles, such as smoke extent, drawn on the same map.",
    )
    points: Annotated[str | None, handle_param("points")] = Field(
        default=None, description="Points handle, such as fire detections or monitor locations.",
    )
    fire_color: FireColor = Field(default="time", description="Colour fires by time since detection or by radiative power.")
    title: str | None = Field(default=None, max_length=200, description="Map title; made from the polygons when omitted.")


def _positions(coordinates: Any) -> list[tuple[float, float]]:
    """Every (lon, lat) position nested in a GeoJSON coordinates value."""
    if not isinstance(coordinates, list | tuple) or not coordinates:
        return []
    first = coordinates[0]
    if isinstance(first, int | float) and len(coordinates) >= 2:
        return [(float(coordinates[0]), float(coordinates[1]))]
    found: list[tuple[float, float]] = []
    for part in coordinates:
        found.extend(_positions(part))
    return found


def _geometries(geometry: Any) -> list[Any]:
    if not isinstance(geometry, dict):
        return []
    if geometry.get("type") == "GeometryCollection":
        return [g for part in geometry.get("geometries") or [] for g in _geometries(part)]
    return [geometry.get("coordinates")]


def _bounds(collections: list[dict[str, Any]]) -> list[float] | None:
    positions = [
        position
        for collection in collections
        for feature in collection["features"]
        if isinstance(feature, dict)
        for coordinates in _geometries(feature.get("geometry"))
        for position in _positions(coordinates)
    ]
    if not positions:
        return None
    lons = [lon for lon, _ in positions]
    lats = [lat for _, lat in positions]
    return [min(lons), min(lats), max(lons), max(lats)]


def _fires(points: tuple[HandleRecord, ...]) -> bool:
    return bool(points) and points[0].descriptor.quantity == FIRE_QUANTITY


# The margin, in degrees, around points framed by their own extent, so one point still has a frame.
_POINT_MARGIN = 0.25


def _points_bounds(record: HandleRecord, points: list[dict[str, Any]]) -> list[float] | None:
    """The region the points were asked for, or their own extent when it records no box."""
    region = region_of(record)
    if region is not None:
        return list(region["bounds"])
    if not points:
        return None
    lons, lats = [p["lon"] for p in points], [p["lat"] for p in points]
    return [
        max(-180.0, min(lons) - _POINT_MARGIN), max(-90.0, min(lats) - _POINT_MARGIN),
        min(180.0, max(lons) + _POINT_MARGIN), min(90.0, max(lats) + _POINT_MARGIN),
    ]


def _union(first: list[float] | None, second: list[float] | None) -> list[float] | None:
    if first is None or second is None:
        return first or second
    return [min(first[0], second[0]), min(first[1], second[1]), max(first[2], second[2]), max(first[3], second[3])]


def _title(records: tuple[HandleRecord, ...]) -> str:
    """What the layers are, over where and when, the place and time from the first handle's record; "Polygon map"
    when it says none."""
    if not records:
        return "Polygon map"
    descriptor = records[0].descriptor
    region = descriptor.region
    place = area_label(region) or (region if isinstance(region, str) and region else None)
    period = descriptor.period
    when = None if period is None else period.start if period.start == period.end else f"{period.start} to {period.end}"
    products = list(dict.fromkeys(r.descriptor.product or "Polygons" for r in (records[0], records[-1])))
    parts = [" and ".join(products)]
    if place:
        parts.append(f"over {place}")
    title = " ".join(parts)
    if when:
        title = f"{title}, {when}"
    return title if (place or when or descriptor.product) else "Polygon map"


async def _render_polygon_map(call: Call[PolygonMapParams]) -> CapabilityResult:
    p = call.params
    records, shown = call.handles("polygons"), call.handles("points")
    if not records and not shown:
        raise refuse(call, "no_layers")
    collections = [polygons_collection(c) for c in await call.open_each("polygons")]
    count = sum(len(c["features"]) for c in collections)
    title = p.title or _title((*records, *shown) if _fires(shown) or not records else records)
    handles = list(call.input_ids())

    payload: dict[str, Any] = {
        "type": "polygon_map",
        "title": title,
        "polygons": [
            {"handle": handle, "geojson": collection} for handle, collection in zip(p.polygons, collections, strict=True)
        ],
        "bounds": _bounds(collections),
        "feature_count": count,
    }
    disclosures: list[str] = []
    if count == 0 and records:
        disclosures.append(NO_POLYGONS)
    elif count:
        disclosures.append(f"The chart data holds {count} polygon feature(s) (polygons).")
    if p.points is not None:
        layer, notes = points_layer(shown[0], await call.open("points"), fire_color=p.fire_color)
        payload["overlays"] = {"points": layer}
        if _fires(shown) or payload["bounds"] is None:
            payload["bounds"] = _union(payload["bounds"], _points_bounds(shown[0], layer["points"]))
        disclosures.extend(notes)
        if _fires(shown) and not layer["points"]:
            disclosures.append(NO_FIRES)

    records_used = (*records, *shown)
    payload["provenance"] = {"source_handles": handles, "sources": sources(records_used)}
    payload["export"] = {"type": "polygon_map", "chart_parameters": {"chart_type": "polygon_map"}, "source_handles": handles}
    payload["metadata"] = {"source_handles": handles}

    ref = await store_and_emit(call, payload)
    values: dict[str, JsonValue] = {"features": count, "handles": len(collections)}
    if "overlays" in payload:
        values["overlay_points"] = len(payload["overlays"]["points"]["points"])
    return call.done(charts=(ref.id,), summary=chart_summary(payload), values=values, disclosures=tuple(disclosures))


render_polygon_map = Capability(
    name="render.polygon_map",
    description="Draw polygons, such as smoke extent, and points, such as fires, on a map when there is no grid.",
    params=PolygonMapParams,
    output_kind=None,
    label="Drawing a polygon map",
    method="The layers were drawn as a map holding {features} feature(s).",
    retrieves=False,
    retry_safe=True,
    run=_render_polygon_map,
)

CAPABILITIES = (render_polygon_map,)
