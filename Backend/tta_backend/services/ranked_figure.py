"""The ``ranked`` chart as a figure: a dot for every day from highest to lowest, event days marked and dated.

Each event day's label is its date and its rank, set beside its marker clear
of the other labels, of the days and of the reference line, and joined to the
marker by a thin leader when it had to move. When not every label fits, the
highest event days keep theirs and the legend says how many are dated.
"""
from __future__ import annotations

import datetime
import math
import textwrap
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import matplotlib.patheffects as patheffects
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, ScalarFormatter

from tta_backend.datasets.printing import plain_number, quantity_name
from tta_backend.domain.charts.ranked import shared_rank

DAY_COLOR = "#8b95a3"
EVENT_COLOR = "#c2410c"
EVENT_EDGE = "#431407"
REFERENCE_COLOR = "#1f2937"
X_LABEL = "Days, ranked from highest to lowest"

# A label's width per character and its height, in units of its font size, as estimated for placing it.
_CHAR_WIDTH = 0.52
_LINE_HEIGHT = 1.25
# The most of the y axis that may be opened above the highest day to hold labels.
_MAX_HEADROOM = 0.3
# The most event days given a label.
MAX_DATED = 14

_Box = tuple[float, float, float, float]  # (x0, y0, x1, y1) in points


@dataclass(frozen=True)
class RankedStyle:
    """Sizes in points."""

    base: float = 10.0
    small: float = 9.0
    day: float = 3.0
    event: float = 7.0


@dataclass(frozen=True)
class _Label:
    text: str
    xy: tuple[float, float]
    marker: tuple[float, float]
    box: _Box


def ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n:,}{suffix}"


def event_label(day: Mapping[str, Any], values: Sequence[float]) -> str:
    """An event day as "Jun 7, 2023 (3rd)", or "(tied 3rd)" when another day has the same value."""
    text = str(day.get("date") or "")
    try:
        date = datetime.date.fromisoformat(text[:10])
        text = f"{date:%b} {date.day}, {date.year}"
    except ValueError:
        pass
    rank, tied = shared_rank(values, float(day["value"]))
    return f"{text} ({'tied ' if tied else ''}{ordinal(rank)})"


def _overlaps(a: _Box, b: _Box) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _place(
    fig: Figure, ax: Any, values: Sequence[float], events: Sequence[Mapping[str, Any]], style: RankedStyle,
    obstacles: Sequence[_Box],
) -> tuple[list[_Label], bool]:
    """Labels for ``events`` (highest first), and whether they all stay inside the axes.

    A label goes right of its marker, above the days, and moves up past what it would cover; one with no room
    on the right goes left of its marker, below the days, and moves down.
    """
    scale = 72 / fig.dpi
    frame = ax.get_window_extent()
    x1, y0, y1 = frame.x1 * scale, frame.y0 * scale, frame.y1 * scale

    def point(x: float, y: float) -> tuple[float, float]:
        px, py = ax.transData.transform((x, y))
        return float(px) * scale, float(py) * scale

    def curve(x: float) -> float:
        """The height, in points, of the day at ``x`` points across."""
        day = min(max(round(float(ax.transData.inverted().transform((x / scale, 0))[0])), 1), len(values))
        return point(day, values[day - 1])[1]

    half, gap, height = style.event / 2, style.event + 5, style.small * _LINE_HEIGHT
    markers = [point(e["position"], e["value"]) for e in events]
    taken: list[_Box] = [*obstacles, *((x - half, y - half, x + half, y + half) for x, y in markers)]
    placed: list[_Label] = []

    def add(event: Mapping[str, Any], marker: tuple[float, float], text: str, left: float, width: float, bottom: float, up: bool) -> None:
        box = (left, bottom, left + width, bottom + height)
        while hit := [other for other in taken if _overlaps(box, other)]:
            bottom = max(o[3] for o in hit) + 0.5 if up else min(o[1] for o in hit) - height - 0.5
            box = (left, bottom, left + width, bottom + height)
        taken.append(box)
        placed.append(_Label(text, (float(event["position"]), float(event["value"])), marker, box))

    # The days only fall to the right, so a label above them clears them all once it clears the one at its left
    # edge, and a label below them once it clears the one at its right edge.
    texts = [event_label(e, values) for e in events]
    widths = [len(t) * style.small * _CHAR_WIDTH for t in texts]
    items = list(zip(events, markers, texts, widths, strict=True))
    for event, (px, py), text, width in reversed(items):
        if px + gap + width <= x1:
            bottom = max(py - height / 2, curve(px + gap) + style.day)
            add(event, (px, py), text, px + gap, width, bottom, True)
    for event, (px, py), text, width in items:
        if px + gap + width > x1:
            bottom = max(min(py - height / 2, curve(px - gap) - style.day - height), y0 + 1)
            add(event, (px, py), text, px - gap - width, width, bottom, False)
    return placed, all(label.box[1] >= y0 and label.box[3] <= y1 for label in placed)


def _draw_labels(fig: Figure, ax: Any, labels: Sequence[_Label], style: RankedStyle) -> None:
    halo = [patheffects.withStroke(linewidth=1.8, foreground="white")]
    for label in labels:
        px, py = label.marker
        x0, y0, x1, y1 = label.box
        middle = (y0 + y1) / 2
        moved = abs(middle - py) > style.small * 0.4
        before = x1 < px
        ax.annotate(
            label.text, xy=label.xy, xytext=((x1 if before else x0) - px, middle - py), textcoords="offset points",
            ha="right" if before else "left", va="center",
            fontsize=style.small, color="#111827", path_effects=halo, zorder=3.5, annotation_clip=False,
            arrowprops={
                "arrowstyle": "-", "color": "#6b7280", "linewidth": 0.6, "shrinkA": 0.5, "shrinkB": style.event / 2,
                "relpos": (1.0 if before else 0.0, 0.5),
            } if moved else None,
        )


def _reference(payload: Mapping[str, Any]) -> tuple[str, float, str] | None:
    found = payload.get("reference")
    if not isinstance(found, Mapping):
        return None
    value = found.get("value")
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        return None
    return str(found.get("label") or "Reference"), float(value), str(found.get("text") or plain_number(value))


def draw_ranked(
    payload: Mapping[str, Any], width: float, height: float, *, title: bool = True, units: str | None = None,
    style: RankedStyle | None = None, dpi: float = 160,
) -> Figure | None:
    """The ranked days on a ``width`` by ``height`` inch figure, or None when there are none.

    ``title`` False leaves the title off, for a figure whose caption carries it; ``units`` replaces the payload's.
    """
    values = [float(v) for v in payload.get("values") or []]
    if not values:
        return None
    style = style or RankedStyle()
    units = str(payload.get("units") or "") if units is None else units
    events = sorted((e for e in payload.get("highlighted") or []), key=lambda e: e["position"])
    reference = _reference(payload)
    count = len(values)

    fig = Figure(figsize=(width, height), dpi=dpi, layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    marked = {int(e["position"]) for e in events}
    others = [(i, v) for i, v in enumerate(values, start=1) if i not in marked]
    ax.plot(
        [i for i, _ in others], [v for _, v in others], linestyle="none", marker="o", markersize=style.day,
        color=DAY_COLOR, markeredgewidth=0, zorder=2,
    )
    ax.plot(
        [e["position"] for e in events], [e["value"] for e in events], linestyle="none", marker="D",
        markersize=style.event, color=EVENT_COLOR, markeredgecolor=EVENT_EDGE, markeredgewidth=0.6, zorder=4,
    )

    shown = [*values, *([reference[1]] if reference else [])]
    low, high = min(shown), max(shown)
    span = (high - low) or abs(high) or 1.0
    # Amounts start at zero unless that would leave the days in the top half of the plot.
    floor = 0.0 if low >= 0 and low < high / 2 else low - span * 0.05
    ax.set_xlim(1 - max(count * 0.02, 0.5), count + max(count * 0.02, 0.5))
    step = [t for t in MaxNLocator(6 if width > 4.5 else 4, integer=True).tick_values(0, count) if 1 < t <= count]
    ax.xaxis.set_major_locator(FixedLocator([1, *step]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x):,}"))
    numbers = ScalarFormatter(useOffset=False, useMathText=True)
    numbers.set_powerlimits((-5, 6))
    ax.yaxis.set_major_formatter(numbers)
    ax.grid(axis="y", linewidth=0.4, color="#e5e7eb")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=style.small)
    ax.set_xlabel(X_LABEL, fontsize=style.base)
    name = quantity_name(str(payload.get("variable") or "")).replace("_", " ") or "Daily value"
    ax.set_ylabel(f"{name} ({units})" if units else name, fontsize=style.base)
    if title:
        size = style.base + 2
        across = max(int(width * 72 * 0.8 / (size * _CHAR_WIDTH)), 20)
        ax.set_title(textwrap.fill(str(payload.get("title") or "Ranked days"), across), fontsize=size)
    if reference:
        ax.axhline(reference[1], linestyle=(0, (5, 3)), linewidth=1.0, color=REFERENCE_COLOR, zorder=3)
        text = f"{reference[0]}: {reference[2]} {units}".rstrip()
        ax.annotate(
            text, xy=(1, reference[1]), xycoords=("axes fraction", "data"), xytext=(-2, 2.5), textcoords="offset points",
            ha="right", va="bottom", fontsize=style.small, color=REFERENCE_COLOR, zorder=5,
            path_effects=[patheffects.withStroke(linewidth=1.8, foreground="white")],
        )

    def legend(dated: int) -> None:
        handles = [Line2D([], [], linestyle="none", marker="o", markersize=style.day + 1, color=DAY_COLOR, markeredgewidth=0)]
        names = [f"{'Other day' if events else 'Day'} ({count - len(events):,})"]
        if events:
            handles.append(Line2D(
                [], [], linestyle="none", marker="D", markersize=style.event, color=EVENT_COLOR,
                markeredgecolor=EVENT_EDGE, markeredgewidth=0.6,
            ))
            what = "with date and rank among these days" if dated == len(events) else f"highest {dated} dated" if dated else ""
            names.append(f"Event day ({len(events):,})" + (f", {what}" if what else ""))
        for old in list(fig.legends):
            old.remove()
        fig.legend(handles, names, loc="outside lower center", ncols=2, fontsize=style.small, frameon=False,
                   handletextpad=0.4, columnspacing=1.6)

    dated = events[:MAX_DATED]
    legend(len(dated))
    tallest = high + (high - floor) * 0.06
    while True:
        # Room above the highest day grows until the labels fit; past its limit the lowest event day loses its label.
        for headroom in (0.0, 0.1, 0.2, _MAX_HEADROOM):
            top = floor + (tallest - floor) / (1 - headroom)
            ax.set_ylim(floor, top)
            fig.draw_without_rendering()
            scale = 72 / fig.dpi
            frame = ax.get_window_extent()
            obstacles: list[_Box] = []
            if reference:
                y = float(ax.transData.transform((1, reference[1]))[1]) * scale
                x0, x1 = frame.x0 * scale, frame.x1 * scale
                wide = len(f"{reference[0]}: {reference[2]} {units}") * style.small * _CHAR_WIDTH
                obstacles = [(x0, y - 1, x1, y + 1), (x1 - wide - 2, y, x1, y + 2.5 + style.small * _LINE_HEIGHT)]
            labels, fits = _place(fig, ax, values, dated, style, obstacles)
            if fits:
                break
        else:
            dated = dated[:-1]
            legend(len(dated))
            continue
        break
    _draw_labels(fig, ax, labels, style)
    # The labels were placed on this layout; it is kept as it is.
    fig.set_layout_engine("none")
    return fig


__all__ = ["MAX_DATED", "RankedStyle", "draw_ranked", "event_label", "ordinal"]
