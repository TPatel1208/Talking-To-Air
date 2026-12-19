"""Figures for a printed document, drawn from a stored payload at print size.

Each figure is drawn for the Word text width (TEXT_WIDTH_IN) or, as one panel
of a two-across panel figure, for half of it less the gap, at PRINT_DPI. The
PNG is exactly that wide in pixels; its height follows what it shows. No title
is drawn inside the image: the document's caption carries it.

Maps (a monitor map table, a polygon map, a heatmap) are drawn in a conformal
projection centred on their extent, over the Natural Earth outlines
``basemap.draw_basemap`` reads from disk. A monitor map colours each site by
the AQI category its row already holds, with the EPA legend on the figure.
Time series and profiles are drawn as the export draws them, at print size.
"""
from __future__ import annotations

import asyncio
import io
import math
from collections.abc import Mapping, Sequence
from typing import Any

import cartopy.crs as ccrs
import matplotlib.patheffects as patheffects
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgba
from matplotlib.dates import ConciseDateFormatter, DayLocator, num2date
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union
from shapely.validation import make_valid

from tta_backend.datasets.standards import load_standards
from tta_backend.documents.artifacts import is_map_table
from tta_backend.documents.basemap import draw_basemap
from tta_backend.domain.charts.monitor_map import (
    AQI_COLORS,
    BELOW_COLOR,
    BELOW_LABEL,
    BEYOND_COLOR,
    BEYOND_LABEL,
    NO_VALUE_COLOR,
    NO_VALUE_LABEL,
)
from tta_backend.services.export_service import ExportService
from tta_backend.services.payload_figures import _colormap, _lines, _number, draw_timeseries

PRINT_DPI = 300
TEXT_WIDTH_IN = 6.5
PANEL_GAP_IN = 0.2
MAX_LABELLED_SITES = 12
# A panel is half as wide, so its labels collide sooner.
MAX_PANEL_LABELLED_SITES = 6

Extent = tuple[float, float, float, float]  # (west, east, south, north), cartopy's order

MAP_KINDS = frozenset({"heatmap", "polygon_map", "monitor_map"})

# A map's height is kept within these fractions of its width.
MIN_HEIGHT_RATIO = 0.45
MAX_HEIGHT_RATIO = 1.1
# A framed extent's height over its width, roughly as drawn, stays in this range,
# so a map fills its figure rather than leaving wide margins.
MIN_FRAME_ASPECT = 0.45
MAX_FRAME_ASPECT = 0.8
# The smallest span, in degrees, a framed extent covers.
MIN_SPAN_DEG = 1.0

GRID_STYLE: dict[str, Any] = {"linewidth": 0.3, "color": "#9ca3af", "alpha": 0.7, "linestyle": (0, (2, 2))}
SITE_EDGE = "#1f2937"
NO_VALUE_EDGE = "#6b7280"
POINT_COLOR = "#111827"
# Smoke densities, lightest first. Where densities overlap only the heaviest is drawn.
SMOKE_COLORS: dict[str, str] = {
    "unknown": "#d39b4a",
    "light": "#e8cf9b",
    "medium": "#c98d3c",
    "heavy": "#7f4a1c",
}
SMOKE_EDGE = "#6b3d12"
SMOKE_ALPHA = 0.8
UNIT_LABELS = {"ug/m3": "µg/m³"}
UNIT_POWERS = {"^-2": "⁻²", "^-3": "⁻³", "^2": "²", "^3": "³"}

_PROFILES = ExportService()


def panel_width_in(count: int) -> float:
    """The width each figure is drawn at when ``count`` figures share one panel figure."""
    return TEXT_WIDTH_IN if count <= 1 else (TEXT_WIDTH_IN - PANEL_GAP_IN) / 2


def figure_kind(payload: Mapping[str, Any]) -> str | None:
    """What the payload is drawn as: a chart type, ``monitor_map`` for a map table, or None."""
    if not isinstance(payload, Mapping):
        return None
    chart_type = payload.get("type")
    if chart_type in ("heatmap", "timeseries", "polygon_map"):
        return str(chart_type)
    if chart_type == "profile":
        return "profile" if payload.get("export") else None
    if is_map_table(payload.get("metadata")):
        return "monitor_map"
    return None


# --- Extents ---------------------------------------------------------------


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _site_positions(payload: Mapping[str, Any]) -> list[tuple[float, float]]:
    found: list[tuple[float, float]] = []
    for row in payload.get("rows") or []:
        if isinstance(row, Mapping):
            lon, lat = _finite(row.get("longitude")), _finite(row.get("latitude"))
            if lon is not None and lat is not None:
                found.append((lon, lat))
    return found


def _overlay_points(payload: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    overlays = payload.get("overlays")
    points = overlays.get("points") if isinstance(overlays, Mapping) else None
    listed = points.get("points") if isinstance(points, Mapping) else None
    return [p for p in listed or [] if isinstance(p, Mapping)]


def _point_positions(points: Sequence[Mapping[str, Any]]) -> list[tuple[float, float]]:
    found: list[tuple[float, float]] = []
    for point in points:
        lon, lat = _finite(point.get("lon")), _finite(point.get("lat"))
        if lon is not None and lat is not None:
            found.append((lon, lat))
    return found


def _bounds(value: Any) -> Extent | None:
    """``[west, south, east, north]`` as an Extent, when it is one."""
    if not isinstance(value, list | tuple) or len(value) != 4:
        return None
    numbers = [_finite(v) for v in value]
    if any(n is None for n in numbers):
        return None
    west, south, east, north = (float(n) for n in numbers if n is not None)
    if east < west or north < south:
        return None
    return (west, east, south, north)


def _framed(west: float, east: float, south: float, north: float) -> Extent:
    """The extent grown to at least MIN_SPAN_DEG each way and to a drawable shape, within the globe."""
    if east - west < MIN_SPAN_DEG:
        centre = (west + east) / 2
        west, east = centre - MIN_SPAN_DEG / 2, centre + MIN_SPAN_DEG / 2
    if north - south < MIN_SPAN_DEG:
        centre = (south + north) / 2
        south, north = centre - MIN_SPAN_DEG / 2, centre + MIN_SPAN_DEG / 2
    # A degree of longitude is cos(latitude) as long as a degree of latitude.
    scale = max(math.cos(math.radians((south + north) / 2)), 0.2)
    aspect = (north - south) / ((east - west) * scale)
    if aspect > MAX_FRAME_ASPECT:
        grow = ((north - south) / (MAX_FRAME_ASPECT * scale) - (east - west)) / 2
        west, east = west - grow, east + grow
    elif aspect < MIN_FRAME_ASPECT:
        grow = ((east - west) * scale * MIN_FRAME_ASPECT - (north - south)) / 2
        south, north = south - grow, north + grow
    return (max(west, -180.0), min(east, 180.0), max(south, -89.5), min(north, 89.5))


def _around_points(positions: Sequence[tuple[float, float]]) -> Extent | None:
    if not positions:
        return None
    lons = [lon for lon, _ in positions]
    lats = [lat for _, lat in positions]
    pad_lon = max((max(lons) - min(lons)) * 0.15, 0.25)
    pad_lat = max((max(lats) - min(lats)) * 0.15, 0.25)
    return _framed(min(lons) - pad_lon, max(lons) + pad_lon, min(lats) - pad_lat, max(lats) + pad_lat)


def _around_bounds(extent: Extent) -> Extent:
    west, east, south, north = extent
    pad_lon = max((east - west) * 0.04, 0.1)
    pad_lat = max((north - south) * 0.04, 0.1)
    return _framed(west - pad_lon, east + pad_lon, south - pad_lat, north + pad_lat)


def _grid_bounds(payload: Mapping[str, Any]) -> Extent | None:
    lats = [v for v in (_finite(x) for x in payload.get("lats") or []) if v is not None]
    lons = [v for v in (_finite(x) for x in payload.get("lons") or []) if v is not None]
    if not lats or not lons:
        return None
    return (min(lons), max(lons), min(lats), max(lats))


def map_extent(payload: Mapping[str, Any]) -> Extent | None:
    """The map's data extent with a margin, or None for a non-map payload or a map with nothing to frame.

    A monitor map frames its sites; a polygon map its features' bounds and its
    overlay points together, so no monitor beside the smoke is cut off; a
    heatmap its region's bounds, or its grid when it has none.
    """
    kind = figure_kind(payload)
    if kind == "monitor_map":
        return _around_points(_site_positions(payload))
    if kind == "polygon_map":
        bounds = _bounds(payload.get("bounds"))
        points = _point_positions(_overlay_points(payload))
        if bounds is None:
            return _around_points(points)
        if points:
            lons = [lon for lon, _ in points]
            lats = [lat for _, lat in points]
            bounds = (min(bounds[0], *lons), max(bounds[1], *lons), min(bounds[2], *lats), max(bounds[3], *lats))
        return _around_bounds(bounds)
    if kind == "heatmap":
        bounds = _bounds(payload.get("bounds")) or _grid_bounds(payload)
        return None if bounds is None else _around_bounds(bounds)
    return None


def shared_extent(payloads: Sequence[Mapping[str, Any]]) -> Extent | None:
    """One extent covering every map among ``payloads``, so panels line up; None when none has one."""
    extents = [e for e in (map_extent(p) for p in payloads) if e is not None]
    if not extents:
        return None
    return _framed(
        min(e[0] for e in extents), max(e[1] for e in extents),
        min(e[2] for e in extents), max(e[3] for e in extents),
    )


# --- Figure scaffolding ----------------------------------------------------


def _is_full(width_in: float) -> bool:
    return width_in > TEXT_WIDTH_IN * 0.75


def _font_sizes(width_in: float) -> tuple[float, float]:
    """Body and small font sizes, in points, for a figure drawn ``width_in`` wide."""
    return (8.0, 7.0) if _is_full(width_in) else (7.0, 6.0)


def _figure(width_in: float, height_in: float) -> Figure:
    """A figure exactly ``width_in`` wide at PRINT_DPI, with its own Agg canvas and constrained layout."""
    width = round(width_in * PRINT_DPI) / PRINT_DPI
    fig = Figure(figsize=(width, height_in), dpi=PRINT_DPI, layout=ConstrainedLayoutEngine(w_pad=0.02, h_pad=0.02))
    FigureCanvasAgg(fig)
    return fig


def _clamped_height(width_in: float, height_in: float) -> float:
    return min(max(height_in, MIN_HEIGHT_RATIO * width_in), MAX_HEIGHT_RATIO * width_in)


def _projection(extent: Extent) -> Any:
    """A Lambert conformal projection centred on the extent; plate carrée near the equator, where it degenerates."""
    west, east, south, north = extent
    centre_lon, centre_lat = (west + east) / 2, (south + north) / 2
    low, high = south + (north - south) / 4, north - (north - south) / 4
    if south * north <= 0 or min(abs(low), abs(high)) < 5:
        return ccrs.PlateCarree(central_longitude=centre_lon)
    return ccrs.LambertConformal(
        central_longitude=centre_lon, central_latitude=centre_lat, standard_parallels=(low, high),
        cutoff=-30 if centre_lat > 0 else 30,
    )


def _projected_aspect(projection: Any, extent: Extent) -> float:
    """Height over width of the extent's outline once projected, as ``set_extent`` frames it."""
    west, east, south, north = extent
    t = np.linspace(0.0, 1.0, 48)
    lons = np.concatenate([west + (east - west) * t, np.full_like(t, east), east - (east - west) * t, np.full_like(t, west)])
    lats = np.concatenate([np.full_like(t, south), south + (north - south) * t, np.full_like(t, north), north - (north - south) * t])
    xyz = projection.transform_points(ccrs.PlateCarree(), lons, lats)
    width = float(np.nanmax(xyz[:, 0]) - np.nanmin(xyz[:, 0]))
    height = float(np.nanmax(xyz[:, 1]) - np.nanmin(xyz[:, 1]))
    return height / width if width > 0 and math.isfinite(height / width) else 1.0


def _map_axes(width_in: float, extent: Extent, below_in: float) -> tuple[Figure, Any]:
    """A figure holding one map of ``extent`` over the basemap, leaving ``below_in`` inches under it for a key."""
    full = _is_full(width_in)
    _, small = _font_sizes(width_in)
    projection = _projection(extent)
    aspect = _projected_aspect(projection, extent)
    # Gridline labels take room on the left and below at full width.
    map_width = width_in - (0.45 if full else 0.08)
    height = _clamped_height(width_in, map_width * aspect + below_in + (0.22 if full else 0.06))
    fig = _figure(width_in, height)
    ax = fig.add_subplot(1, 1, 1, projection=projection)
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    draw_basemap(ax, extent)
    gridlines = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=full, x_inline=False, y_inline=False, **GRID_STYLE)
    if full:
        gridlines.top_labels = False
        gridlines.rotate_labels = False
        gridlines.right_labels = False
        gridlines.xlabel_style = {"size": small - 0.5, "color": "#374151"}
        gridlines.ylabel_style = {"size": small - 0.5, "color": "#374151"}
    ax.spines["geo"].set_linewidth(0.6)
    ax.spines["geo"].set_edgecolor("#374151")
    return fig, ax


def _key_height(entries: int, columns: int, width_in: float, titled: bool) -> float:
    """Inches a figure legend of ``entries`` in ``columns`` takes below the map."""
    base, small = _font_sizes(width_in)
    rows = math.ceil(entries / max(columns, 1))
    return (rows * small * 1.55 + (base * 1.6 if titled else 0.0)) / 72 + 0.08


def _figure_legend(fig: Figure, handles: list[Any], width_in: float, columns: int, title: str | None) -> None:
    base, small = _font_sizes(width_in)
    fig.legend(
        handles=handles, loc="outside lower center", ncols=columns, title=title, fontsize=small,
        title_fontsize=base, frameon=False, handlelength=1.2, handletextpad=0.5, columnspacing=1.4,
        borderaxespad=0.2, labelspacing=0.35,
    )


def _draw_points(ax: Any, points: Sequence[Mapping[str, Any]], width_in: float) -> None:
    positions = _point_positions(points)
    if positions:
        ax.scatter(
            [lon for lon, _ in positions], [lat for _, lat in positions], s=6 if _is_full(width_in) else 4,
            c=POINT_COLOR, linewidths=0, transform=ccrs.PlateCarree(), zorder=4,
        )


def _features(payload: Any) -> list[tuple[BaseGeometry, str]]:
    """Each polygon feature in a list of ``{"handle", "geojson"}`` groups, with its smoke density or ``unknown``."""
    found: list[tuple[BaseGeometry, str]] = []
    for group in payload if isinstance(payload, list) else []:
        geojson = group.get("geojson") if isinstance(group, Mapping) else None
        features = geojson.get("features") if isinstance(geojson, Mapping) else None
        for feature in features if isinstance(features, list) else []:
            if not isinstance(feature, Mapping) or not isinstance(feature.get("geometry"), Mapping):
                continue
            try:
                geometry = shape(feature["geometry"])
            except (ValueError, TypeError, KeyError, AttributeError):
                continue
            if geometry.is_empty:
                continue
            properties = feature.get("properties")
            density = str(properties.get("density") or "unknown").lower() if isinstance(properties, Mapping) else "unknown"
            found.append((geometry, density if density in SMOKE_COLORS else "unknown"))
    return found


# --- Monitor map -----------------------------------------------------------


def _unit_label(unit: Any) -> str:
    text = str(unit or "")
    text = UNIT_LABELS.get(text, text)
    for plain, superscript in UNIT_POWERS.items():
        text = text.replace(plain, superscript)
    return text


def _number_text(value: Any, decimals: int | None) -> str:
    number = _finite(value)
    if number is None:
        return ""
    return f"{number:.{decimals}f}" if decimals is not None else f"{number:g}"


def _legend_entries(rows: Sequence[Mapping[str, Any]], colouring: Mapping[str, Any], *, ranges: bool) -> list[tuple[str, str, bool]]:
    """(label, colour, hollow) for each legend entry: the six EPA categories always, the others when a site uses them."""
    pollutant = str(colouring.get("pollutant") or "")
    standards = load_standards()
    decimals = standards[pollutant].decimals if pollutant in standards else None
    legend = {
        str(entry.get("category")): entry for entry in colouring.get("legend") or [] if isinstance(entry, Mapping)
    }
    used = {str(row.get("aqi_category")) for row in rows}

    def label(category: str) -> str:
        entry = legend.get(category)
        if not ranges or entry is None:
            return category
        low = _number_text(entry.get("concentration_low"), decimals)
        high = _number_text(entry.get("concentration_high"), decimals)
        if low and high:
            return f"{category} ({low}–{high})"
        if high:
            return f"{category} (< {high})"
        if low:
            return f"{category} (> {low})"
        return category

    entries: list[tuple[str, str, bool]] = []
    if BELOW_LABEL in used:
        entries.append((label(BELOW_LABEL), BELOW_COLOR, False))
    entries.extend((label(category), color, False) for category, color in AQI_COLORS.items())
    if BEYOND_LABEL in used:
        entries.append((label(BEYOND_LABEL), BEYOND_COLOR, False))
    if NO_VALUE_LABEL in used:
        entries.append((NO_VALUE_LABEL, "white", True))
    return entries


def _legend_title(colouring: Mapping[str, Any]) -> str:
    pollutant = str(colouring.get("pollutant") or "")
    standards = load_standards()
    name = standards[pollutant].name if pollutant in standards else pollutant.upper()
    period = str(colouring.get("averaging_period") or "")
    unit = _unit_label(colouring.get("unit"))
    words = " ".join(w for w in (name, period, "AQI category") if w)
    return f"{words} ({unit})" if unit else words


def _category_order(colouring: Mapping[str, Any]) -> dict[str, int]:
    """Each category's place in the legend, so worse sites are drawn on top."""
    order = [BELOW_LABEL, *AQI_COLORS, BEYOND_LABEL]
    for entry in colouring.get("legend") or []:
        if isinstance(entry, Mapping) and entry.get("category") not in order:
            order.append(str(entry.get("category")))
    return {category: index for index, category in enumerate(order)}


def _draw_monitor_map(payload: Mapping[str, Any], width_in: float, extent: Extent | None) -> Figure | None:
    rows = [
        row for row in payload.get("rows") or []
        if isinstance(row, Mapping) and _finite(row.get("latitude")) is not None and _finite(row.get("longitude")) is not None
    ]
    extent = extent or map_extent(payload)
    if extent is None:
        return None
    metadata = payload.get("metadata")
    colouring_value = metadata.get("colouring") if isinstance(metadata, Mapping) else None
    colouring: Mapping[str, Any] = colouring_value if isinstance(colouring_value, Mapping) else {}
    full = _is_full(width_in)
    entries = _legend_entries(rows, colouring, ranges=full)
    columns = 2
    fig, ax = _map_axes(width_in, extent, _key_height(len(entries), columns, width_in, titled=True))
    _, small = _font_sizes(width_in)

    order = _category_order(colouring)
    rows.sort(key=lambda row: order.get(str(row.get("aqi_category")), -1))
    size = 34 if full else 20
    valued = [row for row in rows if _finite(row.get("value")) is not None]
    empty = [row for row in rows if _finite(row.get("value")) is None]
    if valued:
        ax.scatter(
            [float(row["longitude"]) for row in valued], [float(row["latitude"]) for row in valued], s=size,
            c=[str(row.get("color") or NO_VALUE_COLOR) for row in valued], edgecolors=SITE_EDGE, linewidths=0.5,
            transform=ccrs.PlateCarree(), zorder=4,
        )
    if empty:
        ax.scatter(
            [float(row["longitude"]) for row in empty], [float(row["latitude"]) for row in empty], s=size,
            facecolors="white", edgecolors=NO_VALUE_EDGE, linewidths=0.8, transform=ccrs.PlateCarree(), zorder=4,
        )
    if len(rows) <= (MAX_LABELLED_SITES if full else MAX_PANEL_LABELLED_SITES):
        halo = [patheffects.withStroke(linewidth=1.6, foreground="white")]
        for row in rows:
            x, y = ax.projection.transform_point(float(row["longitude"]), float(row["latitude"]), ccrs.PlateCarree())
            ax.annotate(
                str(row.get("site_id") or ""), xy=(x, y), xytext=(3.5, 3.5), textcoords="offset points",
                fontsize=small - 0.5, color="#111827", path_effects=halo, zorder=5, annotation_clip=True,
            )

    handles = [
        Line2D(
            [], [], linestyle="none", marker="o", markersize=5.5 if full else 4.5, label=label,
            markerfacecolor=color, markeredgecolor=NO_VALUE_EDGE if hollow else SITE_EDGE, markeredgewidth=0.8 if hollow else 0.5,
        )
        for label, color, hollow in entries
    ]
    _figure_legend(fig, handles, width_in, columns, _legend_title(colouring))
    return fig


# --- Polygon map -----------------------------------------------------------


def _smoke_layers(features: Sequence[tuple[BaseGeometry, str]]) -> list[tuple[str, BaseGeometry]]:
    """Each density's smoke merged into one shape, less what a heavier density covers, lightest first;
    densities left with nothing to show are dropped. "unknown" counts as lighter than light."""
    merged: dict[str, BaseGeometry] = {}
    for density in SMOKE_COLORS:
        shapes = [g if g.is_valid else make_valid(g) for g, d in features if d == density]
        if shapes:
            merged[density] = unary_union(shapes)
    layers: list[tuple[str, BaseGeometry]] = []
    covered: BaseGeometry | None = None
    for density in reversed(SMOKE_COLORS):
        if density not in merged:
            continue
        shown = merged[density] if covered is None else merged[density].difference(covered)
        covered = merged[density] if covered is None else unary_union([covered, merged[density]])
        if not shown.is_empty and shown.area > 0:
            layers.append((density, shown))
    return layers[::-1]


def _draw_polygons(ax: Any, layers: Sequence[tuple[str, BaseGeometry]]) -> None:
    """Fill each density's layer once, so overlapping smoke never darkens past its legend colour."""
    for density, layer in layers:
        ax.add_geometries(
            [layer], crs=ccrs.PlateCarree(), facecolor=to_rgba(SMOKE_COLORS[density], SMOKE_ALPHA),
            edgecolor=SMOKE_EDGE, linewidth=0.5, zorder=1.5,
        )


def _draw_polygon_map(payload: Mapping[str, Any], width_in: float, extent: Extent | None) -> Figure | None:
    extent = extent or map_extent(payload)
    if extent is None:
        return None
    features = _features(payload.get("polygons"))
    layers = _smoke_layers(features)
    drawn = [d for d, _ in layers]
    densities = [d for d in drawn if d != "unknown"]
    below = _key_height(len(drawn), 4, width_in, titled=False) if densities else 0.0
    fig, ax = _map_axes(width_in, extent, below)
    _draw_polygons(ax, layers)
    _draw_points(ax, _overlay_points(payload), width_in)
    if densities:
        handles = [
            Patch(facecolor=to_rgba(SMOKE_COLORS[d], SMOKE_ALPHA), edgecolor=SMOKE_EDGE, linewidth=0.5,
                  label="Smoke, density not given" if d == "unknown" else f"{d.capitalize()} smoke")
            for d in drawn
        ]
        _figure_legend(fig, handles, width_in, len(handles), None)
    return fig


# --- Heatmap ---------------------------------------------------------------


def _draw_heatmap(payload: Mapping[str, Any], width_in: float, extent: Extent | None) -> Figure | None:
    lats, lons, values = payload.get("lats"), payload.get("lons"), payload.get("values")
    if not (isinstance(lats, list) and isinstance(lons, list) and isinstance(values, list) and lats and lons):
        return None
    if not all(isinstance(row, list) for row in values):
        return None
    grid = np.array([[_number(v) for v in row] for row in values], dtype=float)
    if grid.shape != (len(lats), len(lons)):
        return None
    extent = extent or map_extent(payload)
    if extent is None:
        return None
    base, small = _font_sizes(width_in)
    fig, ax = _map_axes(width_in, extent, 0.5 if _is_full(width_in) else 0.42)
    vmin, vmax = _finite(payload.get("vmin")), _finite(payload.get("vmax"))
    mesh = ax.pcolormesh(
        [_number(v) for v in lons], [_number(v) for v in lats], np.ma.masked_invalid(grid), shading="auto",
        cmap=_colormap(payload), vmin=vmin, vmax=vmax, transform=ccrs.PlateCarree(), zorder=1,
    )
    overlays = payload.get("overlays")
    polygons = overlays.get("polygons") if isinstance(overlays, Mapping) else None
    outlines = [geometry for geometry, _ in _features(polygons)]
    if outlines:
        ax.add_geometries(outlines, crs=ccrs.PlateCarree(), facecolor="none", edgecolor=SMOKE_EDGE, linewidth=0.6, zorder=3)
    _draw_points(ax, _overlay_points(payload), width_in)
    colorbar = fig.colorbar(mesh, ax=ax, orientation="horizontal", location="bottom", shrink=0.7, aspect=40, pad=0.02)
    label = str(payload.get("units") or payload.get("variable") or "")
    colorbar.set_label(_unit_label(label), fontsize=base)
    colorbar.ax.tick_params(labelsize=small, width=0.5, length=2.5)
    colorbar.ax.xaxis.get_offset_text().set_fontsize(small)
    colorbar.outline.set_linewidth(0.5)
    return fig


# --- Time series and profile -----------------------------------------------


def _print_fonts(fig: Figure, width_in: float) -> None:
    base, small = _font_sizes(width_in)
    for ax in fig.axes:
        ax.title.set_fontsize(base)
        ax.xaxis.label.set_fontsize(base)
        ax.yaxis.label.set_fontsize(base)
        ax.tick_params(labelsize=small, width=0.6, length=3)
        ax.xaxis.get_offset_text().set_fontsize(small)
        ax.yaxis.get_offset_text().set_fontsize(small)
        for spine in ax.spines.values():
            spine.set_linewidth(0.6)
        legend = ax.get_legend()
        if legend is not None:
            for text in legend.get_texts():
                text.set_fontsize(small)


def _daily_dates(payload: Mapping[str, Any]) -> list[pd.Timestamp] | None:
    """The distinct dates of a series whose every time is a midnight, as daily values are; else None."""
    found: set[pd.Timestamp] = set()
    for line in _lines(payload):
        times = pd.to_datetime(line.get("times") or [], utc=True, errors="coerce")
        for time in times:
            if pd.isna(time):
                continue
            if time != time.normalize():
                return None
            found.add(time)
    return sorted(found) or None


def _day_label(x: float, _: Any) -> str:
    day = num2date(x)  # type: ignore[no-untyped-call]  # matplotlib leaves it unannotated
    return f"{day:%b} {day.day}"


def _date_axis(ax: Any, dates: Sequence[pd.Timestamp]) -> None:
    """Ticks on days, labelled like Jun 6, with the year in the axis label when there is one year."""
    days = (dates[-1] - dates[0]).days + 1
    ax.xaxis.set_major_locator(DayLocator(interval=max(1, math.ceil(days / 8))))  # type: ignore[no-untyped-call]  # matplotlib leaves it unannotated
    ax.xaxis.set_major_formatter(FuncFormatter(_day_label))
    pad = pd.Timedelta(hours=12)
    ax.set_xlim(dates[0] - pad, dates[-1] + pad)
    years = sorted({d.year for d in dates})
    ax.set_xlabel(f"Date, {years[0]}" if len(years) == 1 else f"Date, {years[0]}–{years[-1]}")


# Above this many lines the key goes below the plot, where it covers none of them.
_KEY_INSIDE_MAX = 4
_KEY_COLUMNS = 3


def _draw_timeseries(payload: Mapping[str, Any], width_in: float, extent: Extent | None) -> Figure | None:
    height = width_in * (0.5 if _is_full(width_in) else 0.72)
    labelled = [line for line in _lines(payload) if line.get("times")]
    below = len(labelled) > _KEY_INSIDE_MAX
    if below:
        _, small = _font_sizes(width_in)
        height += math.ceil(len(labelled) / _KEY_COLUMNS) * small * 1.7 / 72
    fig = draw_timeseries(payload, round(width_in * PRINT_DPI) / PRINT_DPI, height, title=False)
    if fig is None:
        return None
    fig.set_dpi(PRINT_DPI)
    FigureCanvasAgg(fig)
    fig.set_layout_engine("constrained")
    first = fig.axes[0]
    dates = _daily_dates(payload)
    if dates is not None:
        _date_axis(first, dates)
    else:
        first.xaxis.set_major_formatter(ConciseDateFormatter(first.xaxis.get_major_locator()))  # type: ignore[no-untyped-call]  # matplotlib leaves it unannotated
    first.tick_params(axis="x", rotation=0)
    legend = first.get_legend()
    if below and legend is not None:
        handles = [h for h in legend.legend_handles if h is not None]
        labels = [text.get_text() for text in legend.get_texts()]
        legend.remove()
        _, small = _font_sizes(width_in)
        fig.legend(handles, labels, loc="outside lower center", ncols=_KEY_COLUMNS, fontsize=small, frameon=False)
    for ax in fig.axes:
        ax.set_ylabel(_unit_label(ax.get_ylabel()))
        for line in ax.get_lines():
            line.set_markersize(3 if _is_full(width_in) else 2.5)
            line.set_linewidth(1.1)
    _print_fonts(fig, width_in)
    return fig


def _draw_profile(payload: Mapping[str, Any], width_in: float, extent: Extent | None) -> Figure | None:
    export = payload.get("export")
    if not isinstance(export, dict):
        return None
    fig = _PROFILES._plot_profile_figure(dict(payload), export)
    height = width_in * (0.75 if _is_full(width_in) else 1.1)
    fig.set_size_inches(round(width_in * PRINT_DPI) / PRINT_DPI, height)
    fig.set_dpi(PRINT_DPI)
    fig.set_layout_engine("constrained")
    for ax in fig.axes:
        ax.set_title("")
        for line in ax.get_lines():
            line.set_markersize(3)
            line.set_linewidth(1.1)
    _print_fonts(fig, width_in)
    return fig


_DRAWERS = {
    "monitor_map": _draw_monitor_map,
    "polygon_map": _draw_polygon_map,
    "heatmap": _draw_heatmap,
    "timeseries": _draw_timeseries,
    "profile": _draw_profile,
}


def draw_figure(payload: Mapping[str, Any], width_in: float = TEXT_WIDTH_IN, extent: Extent | None = None) -> Figure | None:
    """The payload drawn as a print figure, or None for a payload it cannot draw.

    ``extent`` (west, east, south, north) replaces a map's own; other kinds ignore it.
    """
    kind = figure_kind(payload)
    drawer = _DRAWERS.get(kind or "")
    return None if drawer is None else drawer(payload, width_in, extent)


def _render(payload: Mapping[str, Any], width_in: float, extent: Extent | None, dpi: int) -> bytes | None:
    fig = draw_figure(payload, width_in, extent)
    if fig is None:
        return None
    output = io.BytesIO()
    fig.savefig(output, format="png", dpi=dpi, facecolor="white")
    return output.getvalue()


async def print_png(
    payload: Mapping[str, Any], *, width_in: float = TEXT_WIDTH_IN, extent: Extent | None = None, dpi: int = PRINT_DPI,
) -> bytes | None:
    """The payload as a PNG at ``dpi`` (PRINT_DPI unless given), about ``width_in * dpi`` pixels wide; None for one
    it cannot draw.

    ``extent`` replaces a map's own, so panels of one figure share it. The
    drawing runs on a worker thread.
    """
    return await asyncio.to_thread(_render, payload, width_in, extent, dpi)


__all__ = [
    "MAP_KINDS",
    "MAX_LABELLED_SITES",
    "MAX_PANEL_LABELLED_SITES",
    "PANEL_GAP_IN",
    "PRINT_DPI",
    "TEXT_WIDTH_IN",
    "Extent",
    "draw_figure",
    "figure_kind",
    "map_extent",
    "panel_width_in",
    "print_png",
    "shared_extent",
]
