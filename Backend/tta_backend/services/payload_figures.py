"""Figures and data files drawn from a stored chart payload alone.

A chart a harness run drew may render a handle the backend derived, which
the data service cannot open, so these read nothing but the payload: a PNG of
a heatmap from the grid the payload carries, of a time series from its lines,
of a profile from its layers and of ranked days from its days; CSV rows of a
time series's lines, of a profile's layers and of ranked days, which the
payload holds in full. Any other chart type has neither, and the functions say
so by returning None.
"""
from __future__ import annotations

import asyncio
import base64
import csv
import io
import textwrap
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import pandas as pd
import matplotlib.patheffects as patheffects
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure

from tta_backend.datasets.printing import quantity_name
from tta_backend.services import overlay_store
from tta_backend.services.export_service import ExportService
from tta_backend.services.ranked_figure import draw_ranked
from tta_backend.utils.csv_cells import safe_cell

# Chart types each function can draw or tabulate from the payload.
FIGURE_TYPES = frozenset({"heatmap", "timeseries", "profile", "ranked", "satellite_image", "weather_chart"})
ROW_TYPES = frozenset({"timeseries", "profile", "ranked"})
# A time series line with at most this many points marks each one.
MARKED_POINTS = 60

_PROFILES = ExportService()


def _figure(width: float, height: float) -> Figure:
    return Figure(figsize=(width, height))


def _png(fig: Figure) -> bytes:
    fig.tight_layout()
    output = io.BytesIO()
    fig.savefig(output, format="png", dpi=160, bbox_inches="tight")
    return output.getvalue()


def _number(value: Any) -> float:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else float("nan")


def _colormap(payload: Mapping[str, Any]) -> Any:
    lut = (payload.get("colormap") or {}).get("lut")
    if isinstance(lut, list) and lut and all(isinstance(c, list) and len(c) == 4 for c in lut):
        return ListedColormap(np.asarray(lut, dtype=float) / 255.0)
    return "viridis"


HIGH_COLOR, LOW_COLOR, PLACE_COLOR = "#1d4ed8", "#b91c1c", "#facc15"
# A contour at least this long, in degrees, carries its height.
_LABELLED_DEGREES = 6.0


def _entries(overlay: Any) -> list[Mapping[str, Any]]:
    return [e for e in overlay or [] if isinstance(e, Mapping)]


def _centred(entry: Mapping[str, Any]) -> bool:
    return bool(np.isfinite([_number(entry.get("lon")), _number(entry.get("lat"))]).all())


def draw_upper_air(ax: Any, payload: Mapping[str, Any], *, fontsize: float = 8.0, every: int = 1, **placed: Any) -> None:
    """The height contours, wind barbs, highs, lows and marked place of an upper-air chart; nothing for another map.

    ``every`` draws one barb in that many each way, and ``placed`` holds the
    ``transform`` of a projected map.
    """
    overlays = payload.get("overlays")
    if not isinstance(overlays, Mapping):
        return
    halo = [patheffects.withStroke(linewidth=fontsize / 4, foreground="white")]
    contours = overlays.get("contours") or {}
    for feature in _entries((contours.get("geojson") or {}).get("features")):
        points = np.asarray((feature.get("geometry") or {}).get("coordinates") or [], dtype=float)
        if points.ndim != 2 or len(points) < 2:
            continue
        ax.plot(points[:, 0], points[:, 1], color="#111827", linewidth=fontsize / 11, zorder=2.5, **placed)
        if np.hypot(*np.diff(points, axis=0).T).sum() >= _LABELLED_DEGREES:
            x, y = points[len(points) // 2]
            ax.text(
                x, y, f"{_number((feature.get('properties') or {}).get('level')):.0f}", fontsize=fontsize * 0.75, ha="center",
                va="center", color="#111827", path_effects=halo, zorder=3.5, clip_on=True, **placed,
            )
    barbs = [b for b in _entries((overlays.get("barbs") or {}).get("points")) if _centred(b)]
    if barbs:
        rows = {lat: i for i, lat in enumerate(sorted({b["lat"] for b in barbs}))}
        cols = {lon: i for i, lon in enumerate(sorted({b["lon"] for b in barbs}))}
        barbs = [b for b in barbs if rows[b["lat"]] % every == 0 and cols[b["lon"]] % every == 0]
        speed = np.array([_number(b.get("speed")) for b in barbs])
        towards = np.radians([_number(b.get("direction")) + 180 for b in barbs])
        ax.barbs(
            np.array([b["lon"] for b in barbs]), np.array([b["lat"] for b in barbs]), speed * np.sin(towards),
            speed * np.cos(towards), length=fontsize * 0.55, linewidth=fontsize / 16, color="#1f2937", zorder=3, **placed,
        )
    for mark in _entries(overlays.get("marks")):
        if not _centred(mark):
            continue
        x, y = mark["lon"], mark["lat"]
        if mark.get("kind") == "place":
            ax.plot(
                [x], [y], marker="*", markersize=fontsize * 1.4, markerfacecolor=PLACE_COLOR, markeredgecolor="#111827",
                markeredgewidth=0.7, linestyle="none", zorder=5, **placed,
            )
            continue
        high = mark.get("kind") == "high"
        ax.text(
            x, y, "H" if high else "L", fontsize=fontsize * 2, fontweight="bold", ha="center", va="center",
            color=HIGH_COLOR if high else LOW_COLOR, path_effects=halo, zorder=4.5, clip_on=True, **placed,
        )


def _heatmap(payload: dict[str, Any]) -> bytes | None:
    lats, lons, values = payload.get("lats"), payload.get("lons"), payload.get("values")
    if not (isinstance(lats, list) and isinstance(lons, list) and isinstance(values, list) and lats and lons):
        return None
    grid = np.array([[_number(v) for v in row] for row in values], dtype=float)
    if grid.shape != (len(lats), len(lons)):
        return None
    fig = _figure(8, 6)
    ax = fig.subplots()
    vmin, vmax = payload.get("vmin"), payload.get("vmax")
    mesh = ax.pcolormesh(
        [_number(v) for v in lons], [_number(v) for v in lats], grid, shading="auto", cmap=_colormap(payload),
        vmin=vmin if isinstance(vmin, int | float) else None, vmax=vmax if isinstance(vmax, int | float) else None,
    )
    points = ((payload.get("overlays") or {}).get("points") or {}).get("points") or []
    if points:
        ax.scatter([_number(p.get("lon")) for p in points], [_number(p.get("lat")) for p in points],
                   s=12, c=[str(p.get("color") or "black") for p in points], marker="o", linewidths=0)
    draw_upper_air(ax, payload)
    fig.colorbar(mesh, ax=ax, label=str(payload.get("units") or quantity_name(str(payload.get("variable") or ""))))
    ax.set_title("\n".join(textwrap.wrap(str(payload.get("title") or payload.get("variable") or "Map"), 60)))
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect("equal", adjustable="box")
    return _png(fig)


def _lines(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    series = payload.get("series")
    if isinstance(series, list) and series and all(isinstance(line, dict) for line in series):
        return series
    return [{
        "label": payload.get("variable") or "value", "units": payload.get("units") or "",
        "times": payload.get("times") or [], "values": payload.get("values") or [],
    }]


def draw_timeseries(payload: Mapping[str, Any], width: float, height: float, *, title: bool = True) -> Figure | None:
    """The time series drawn on a ``width`` by ``height`` inch figure, or None when no line has times.

    ``title`` False leaves the title off, for a figure whose caption carries it.
    """
    lines = [line for line in _lines(payload) if line.get("times")]
    if not lines:
        return None
    fig = _figure(width, height)
    ax = fig.subplots()
    axes: dict[str, Any] = {}
    instants: set[pd.Timestamp] = set()
    for line in lines:
        units = str(line.get("units") or "")
        if units not in axes:
            axes[units] = ax if not axes else ax.twinx()
            axes[units].set_ylabel(units)
        times = pd.to_datetime(line.get("times"), utc=True, errors="coerce")
        instants.update(t for t in times if not pd.isna(t))
        # A line alone draws nothing through a single reading, so short series also mark each point.
        marker = "o" if len(times) <= MARKED_POINTS else None
        axes[units].plot(
            times, [_number(v) for v in line.get("values") or []], linewidth=1.3, marker=marker, markersize=4,
            label=str(line.get("label") or ""),
        )
    if len(instants) == 1:
        # One instant gives the axis no span, and matplotlib then spreads it over years.
        (only,) = instants
        ax.set_xlim(only - pd.Timedelta(days=1), only + pd.Timedelta(days=1))
    if title:
        ax.set_title(str(payload.get("title") or "Time series"))
    ax.set_xlabel("Time (UTC)")
    ax.tick_params(axis="x", rotation=30)
    handles = [h for target in axes.values() for h in target.get_legend_handles_labels()[0]]
    if len(handles) > 1:
        ax.legend(handles=handles, loc="best", fontsize="small")
    return fig


def _timeseries(payload: dict[str, Any]) -> bytes | None:
    fig = draw_timeseries(payload, 10, 5)
    return None if fig is None else _png(fig)


def _ranked(payload: dict[str, Any]) -> bytes | None:
    fig = draw_ranked(payload, 10, 5.5)
    if fig is None:
        return None
    output = io.BytesIO()
    fig.savefig(output, format="png")
    return output.getvalue()


def _ranked_rows(payload: dict[str, Any]) -> list[list[Any]]:
    """One row per day, highest first; days of equal value share a rank."""
    values, dates = payload.get("values") or [], payload.get("dates") or []
    events = {day.get("date") for day in payload.get("highlighted") or []}
    first = {value: rank for rank, value in reversed(list(enumerate(values, start=1)))}
    rows: list[list[Any]] = [["rank", "date", "value", "units", "event day"]]
    for date, value in zip(dates, values, strict=True):
        rows.append([first[value], date, value, payload.get("units") or "", "yes" if date in events else "no"])
    return rows


def stored_picture(payload: Mapping[str, Any]) -> bytes | None:
    """The PNG a chart carries as its ``image``, or None when it holds none."""
    image = payload.get("image")
    try:
        return base64.b64decode(image["data"], validate=True) if isinstance(image, Mapping) else None
    except (KeyError, TypeError, ValueError):
        return None


async def figure_png(payload: dict[str, Any]) -> bytes | None:
    """The chart as a PNG drawn from its payload, or None for a type it cannot draw."""
    chart_type = payload.get("type")
    if chart_type == "heatmap":
        return await asyncio.to_thread(_heatmap, payload)
    if chart_type == "timeseries":
        return await asyncio.to_thread(_timeseries, payload)
    if chart_type == "ranked":
        return await asyncio.to_thread(_ranked, payload)
    if chart_type == "profile" and payload.get("export"):
        return await _PROFILES.build_chart_png(payload, {})
    if chart_type == "weather_chart":
        return stored_picture(payload)
    if chart_type == "satellite_image":
        return await asyncio.to_thread(overlay_store.read_overlay, (payload.get("overlay") or {}).get("_path") or "")
    return None


async def chart_rows(payload: dict[str, Any]) -> list[list[Any]] | None:
    """The chart's data as CSV rows, header first, or None for a type whose payload does not hold its data in full."""
    chart_type = payload.get("type")
    if chart_type == "timeseries":
        rows: list[list[Any]] = [["series", "time", "value", "units", "handle"]]
        for line in _lines(payload):
            for time, value in zip(line.get("times") or [], line.get("values") or [], strict=False):
                rows.append([line.get("label") or "", time, value, line.get("units") or "", line.get("handle") or ""])
        return rows
    if chart_type == "profile" and payload.get("export"):
        return [row async for row in _PROFILES.iter_chart_csv_rows(payload, {})]
    if chart_type == "ranked":
        return _ranked_rows(payload)
    return None


def csv_bytes(rows: Iterable[Iterable[Any]]) -> bytes:
    """``rows`` as CSV; a text cell a spreadsheet would take for a formula is quoted (``safe_cell``)."""
    output = io.StringIO()
    writer = csv.writer(output)
    for row in rows:
        writer.writerow([safe_cell(cell) for cell in row])
    return output.getvalue().encode("utf-8")


__all__ = ["FIGURE_TYPES", "ROW_TYPES", "chart_rows", "csv_bytes", "draw_timeseries", "draw_upper_air", "figure_png", "stored_picture"]
