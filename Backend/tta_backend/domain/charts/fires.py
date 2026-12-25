"""How fire detections are coloured on a map: by time since detection, or by fire radiative power.

The time bins are those of NASA's FIRMS fire map, dark red for the newest
through pale yellow for the oldest. FIRMS publishes neither its exact colours
nor a scale for radiative power, so the colours and the power bins are ours.
Those bins separate only the last day, so a longer period is coloured by date,
in the same colours.
"""
from __future__ import annotations

import datetime
from dataclasses import dataclass
from typing import Any, Literal

import pandas as pd

QUANTITY = "fire_radiative_power"
FireColor = Literal["time", "frp"]

# Upper edge in hours (exclusive), label, colour; the last bin is open.
TIME_BINS: tuple[tuple[float, str, str], ...] = (
    (1, "Under 1 hour", "#7f0000"),
    (3, "1 to 3 hours", "#e60000"),
    (6, "3 to 6 hours", "#ff7f00"),
    (12, "6 to 12 hours", "#ffc800"),
    (24, "12 to 24 hours", "#fff03c"),
    (float("inf"), "Over 24 hours", "#fffbc8"),
)
# Upper edge in MW (exclusive), label, colour.
FRP_BINS: tuple[tuple[float, str, str], ...] = (
    (10, "Under 10 MW", "#ffe680"),
    (50, "10 to 50 MW", "#ffb000"),
    (100, "50 to 100 MW", "#f46a00"),
    (500, "100 to 500 MW", "#d00000"),
    (float("inf"), "500 MW or more", "#5c0011"),
)
NO_FRP = ("FRP not given", "#9ca3af")

# A map draws at most this many detections.
MAX_DRAWN = 5_000


def reference_time(period_end: str | None, retrieved: datetime.datetime) -> datetime.datetime:
    """The instant time since detection counts back from: the end of the period's last UTC day, or when the
    detections were retrieved if that came first."""
    retrieved = retrieved.astimezone(datetime.UTC)
    if period_end is None:
        return retrieved
    last = datetime.date.fromisoformat(period_end[:10])
    end = datetime.datetime.combine(last + datetime.timedelta(days=1), datetime.time(0), tzinfo=datetime.UTC)
    return min(end, retrieved)


@dataclass(frozen=True)
class DateSpan:
    first: datetime.date
    last: datetime.date
    color: str

    @property
    def label(self) -> str:
        first = f"{self.first:%b} {self.first.day}"
        if self.first == self.last:
            return first
        return f"{first} to {self.last.day}" if self.first.month == self.last.month else f"{first} to {self.last:%b} {self.last.day}"


def date_spans(start: str | None, end: str | None) -> tuple[DateSpan, ...]:
    """A period of more than one day as at most six spans of whole UTC days, oldest first; none for one day."""
    if start is None or end is None:
        return ()
    first, last = datetime.date.fromisoformat(start[:10]), datetime.date.fromisoformat(end[:10])
    days = (last - first).days + 1
    if days < 2:
        return ()
    colors = [color for _, _, color in reversed(TIME_BINS)]
    count = min(days, len(colors))
    edges = [first + datetime.timedelta(days=round(i * days / count)) for i in range(count + 1)]
    return tuple(
        DateSpan(edges[i], edges[i + 1] - datetime.timedelta(days=1), colors[round(i * (len(colors) - 1) / (count - 1))])
        for i in range(count)
    )


def _color(value: float, bins: tuple[tuple[float, str, str], ...]) -> str:
    return next(color for edge, _, color in bins if value < edge)


def fire_points(
    frame: pd.DataFrame, color_by: FireColor, reference: datetime.datetime, spans: tuple[DateSpan, ...] = (),
) -> tuple[list[dict[str, Any]], int]:
    """Each detection drawn, coloured and in drawing order (newest or strongest last, so on top), and how many
    there were. Over MAX_DRAWN, the strongest are kept. ``spans`` colours by date in place of by hours."""
    total = len(frame)
    if total > MAX_DRAWN:
        frame = frame.sort_values("value", ascending=False, na_position="last", kind="stable").head(MAX_DRAWN)
    by = "time" if color_by == "time" else "value"
    points: list[dict[str, Any]] = []
    for row in frame.sort_values(by, na_position="first", kind="stable").to_dict(orient="records"):
        value = None if pd.isna(row["value"]) else float(row["value"])
        when = pd.Timestamp(row["time"])
        if color_by == "time" and spans:
            color = next((s.color for s in spans if when.date() <= s.last), spans[-1].color)
        elif color_by == "time":
            color = _color((reference - when).total_seconds() / 3600, TIME_BINS)
        else:
            color = NO_FRP[1] if value is None else _color(value, FRP_BINS)
        confidence = row.get("confidence")
        points.append({
            "lat": float(row["lat"]), "lon": float(row["lon"]), "value": value, "color": color,
            "time": when.strftime("%Y-%m-%dT%H:%MZ"), "confidence": None if pd.isna(confidence) else str(confidence),
        })
    return points, total


def fire_legend(
    color_by: FireColor, reference: datetime.datetime, points: list[dict[str, Any]], spans: tuple[DateSpan, ...] = (),
) -> dict[str, Any]:
    if color_by == "time" and spans:
        return {"title": "Fires by date (UTC)", "entries": [{"label": s.label, "color": s.color} for s in spans]}
    if color_by == "time":
        title, bins = f"Fires by time before {reference:%Y-%m-%d %H:%M} UTC", TIME_BINS
    else:
        title, bins = "Fires by radiative power (FRP)", FRP_BINS
    entries = [{"label": label, "color": color} for _, label, color in bins]
    if color_by == "frp" and any(p["value"] is None for p in points):
        entries.append({"label": NO_FRP[0], "color": NO_FRP[1]})
    return {"title": title, "entries": entries}
