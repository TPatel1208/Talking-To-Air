"""The lineage part of a figure or table caption: what was measured, where, when, and from what source.

Built only from what a chart or table recorded (its sources' quantity,
product and period, and the monitors or features it holds) and the area its
handles name, as "PM2.5 daily mean at 10 monitors, New Jersey, July 15–17,
2026. Source: EPA AQS (preliminary)." Anything not recorded is left out,
never guessed.
"""
from __future__ import annotations

import datetime
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from tta_backend.datasets.printing import prose_date, quantity_name
from tta_backend.datasets.registry import load_registry
from tta_backend.documents.artifacts import is_map_table
from tta_backend.domain.charts.fires import QUANTITY as FIRE_QUANTITY
from tta_backend.domain.weather.variables import VARIABLES

# Products whose readings are preliminary by nature.
PRELIMINARY_PRODUCTS = frozenset({"AirNow", "AirNow weather"})
# Products whose series lines and map points are monitors.
MONITOR_PRODUCTS = frozenset({"AirNow", "AirNow weather", "EPA AQS"})
# A caption names at most this many quantities before leaving them out.
_MAX_QUANTITIES = 2


def recorded_sources(payload: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """The sources a chart (``provenance.sources``) or a table (``metadata.sources``) recorded."""
    for holder in (payload.get("provenance"), payload.get("metadata")):
        if isinstance(holder, Mapping) and isinstance(holder.get("sources"), list):
            return [s for s in holder["sources"] if isinstance(s, Mapping)]
    return []


def source_products(source: Mapping[str, Any]) -> list[str]:
    """The products behind one recorded source: its own, or those of the inputs it was computed from."""
    product, several = source.get("product"), source.get("products")
    found = [product, *(several if isinstance(several, list) else [])]
    return [p for p in found if isinstance(p, str) and p]


def source_handles(payload: Mapping[str, Any]) -> list[str]:
    """The handles a chart or table was drawn from."""
    found: list[str] = [str(s["handle"]) for s in recorded_sources(payload) if isinstance(s.get("handle"), str)]
    for holder in (payload.get("provenance"), payload.get("metadata")):
        if isinstance(holder, Mapping) and isinstance(holder.get("source_handles"), list):
            found.extend(str(h) for h in holder["source_handles"] if isinstance(h, str))
    return list(dict.fromkeys(found))


def _date(value: Any) -> datetime.date | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.datetime.fromisoformat(value.replace("Z", "+00:00")).date()
    except ValueError:
        return None


def date_span(periods: Iterable[Mapping[str, Any]]) -> str | None:
    """The days the periods cover together, as "July 15, 2026", "July 15–17, 2026",
    "June 30 – July 2, 2026" or "December 30, 2025 – January 2, 2026"."""
    starts: list[datetime.date] = []
    ends: list[datetime.date] = []
    for period in periods:
        start, end = _date(period.get("start")), _date(period.get("end"))
        if start is None or end is None:
            continue
        starts.append(start)
        ends.append(end)
    if not starts:
        return None
    first, last = min(starts), max(ends)
    if last < first:
        first, last = last, first
    if first == last:
        return prose_date(first)
    if first.year != last.year:
        return f"{prose_date(first)} – {prose_date(last)}"
    if first.month != last.month:
        return f"{first:%B} {first.day} – {last:%B} {last.day}, {last.year}"
    return f"{first:%B} {first.day}–{last.day}, {last.year}"


def panel_dates(payloads: Sequence[Mapping[str, Any]]) -> list[str] | None:
    """Each payload's days, as date_span gives them and without the year when every one ends in the same
    year; None when a payload records no days or two payloads cover the same days."""
    spans = [date_span(s["period"] for s in recorded_sources(p) if isinstance(s.get("period"), Mapping)) for p in payloads]
    if any(span is None for span in spans) or len(set(spans)) != len(spans):
        return None
    found = [span for span in spans if span is not None]
    years = {span[-4:] for span in found}
    if len(years) == 1 and all(span.count(", ") == 1 for span in found):
        return [span[:-6] for span in found]
    return found


def product_name(product: str) -> str:
    """A product as a caption credits it: a satellite collection by its provider and instrument when the registry has them."""
    config = load_registry().get(product)
    if config is None:
        return product
    named = " ".join(part for part in (config.provider, config.instrument) if part)
    label = config.short_name or product
    return f"{named} {label}".strip() if named and named not in label else label


# Names a recorded quantity may spell in lower case, as a caption prints them.
NAMES = {"no2": "NO2", "o3": "O3", "so2": "SO2", "co": "CO", "hcho": "HCHO", "pm25": "PM2.5", "pm10": "PM10", "aod": "AOD"}


def quantity_text(quantity: str) -> str:
    """A weather variable by its name; fire detections as such; any other recorded quantity as a caption prints it: words, not snake case, its qualifiers in brackets or after a
    comma left out, a leading "the" after the pollutant dropped, and chemical names in capitals."""
    if quantity == FIRE_QUANTITY:
        return "active fire detections"
    if quantity in VARIABLES:
        return VARIABLES[quantity].name
    named = quantity_name(quantity)
    if named != quantity:
        return named
    text = re.split(r"[(,]", quantity, maxsplit=1)[0].replace("_", " ")
    words = [NAMES.get(word.lower(), word) for word in text.split()]
    if len(words) > 2 and words[1].lower() == "the":
        del words[1]
    return " ".join(words)


def _monitors(payloads: Sequence[Mapping[str, Any]], products: set[str]) -> int | None:
    """How many monitors the payloads show, when they show monitors at all."""
    if not products or not products <= MONITOR_PRODUCTS:
        return None
    sites: set[str] = set()
    for payload in payloads:
        if is_map_table(payload.get("metadata")):
            sites.update(str(row.get("site_id")) for row in payload.get("rows") or [] if isinstance(row, Mapping))
        elif payload.get("type") == "timeseries" and isinstance(payload.get("series"), list):
            sites.update(str(line.get("label") or i) for i, line in enumerate(payload["series"]) if isinstance(line, Mapping))
        else:
            return None
    return len(sites) or None


def _weather_chart(payloads: Sequence[Mapping[str, Any]]) -> str | None:
    """What a Storm Prediction Center chart shows, with its hour; None when a payload is not one."""
    if not payloads or any(p.get("type") != "weather_chart" for p in payloads):
        return None
    hours = {str(p.get("valid_time") or "")[11:16] for p in payloads}
    at = f" at {hour} UTC" if len(hours) == 1 and (hour := next(iter(hours))) else ""
    return f"850 mb heights, temperature, dew point and wind from weather balloons{at}"


def _upper_air(payloads: Sequence[Mapping[str, Any]]) -> str | None:
    """What an upper-air chart shows, with its hour and how to read its lines; None when a payload is not one."""
    hours: list[str] = []
    interval = None
    for payload in payloads:
        overlays = payload.get("overlays")
        contours = overlays.get("contours") if isinstance(overlays, Mapping) else None
        if not isinstance(contours, Mapping):
            return None
        interval = contours.get("interval")
        valid = payload.get("valid_time")
        if isinstance(valid, str) and len(valid) >= 16:
            hours.append(f"{valid[11:16]} UTC")
    if not payloads:
        return None
    at = f" at {hours[0]}" if len(hours) == len(payloads) and len(set(hours)) == 1 else ""
    every = f" every {interval:g} m" if isinstance(interval, int | float) else ""
    return f"850 hPa temperature (colour), height contours{every} and wind barbs (knots){at}"


def _only_points(payload: Mapping[str, Any]) -> bool:
    """Whether a polygon map was given points and no polygons."""
    return bool(payload.get("overlays")) and not payload.get("polygons")


def _features(payloads: Sequence[Mapping[str, Any]]) -> int | None:
    if not payloads or any(p.get("type") != "polygon_map" for p in payloads):
        return None
    if any(_only_points(p) for p in payloads):
        return None
    counts = [p.get("feature_count") for p in payloads]
    return sum(c for c in counts if isinstance(c, int)) if all(isinstance(c, int) for c in counts) else None


@dataclass(frozen=True)
class LineageText:
    """A caption's lineage: what was measured, where and when, as one sentence, and its source sentence;
    each empty when nothing for it was recorded."""

    what: str = ""
    source: str = ""

    def __str__(self) -> str:
        return " ".join(part for part in (self.what, self.source) if part)


def lineage(
    payloads: Sequence[Mapping[str, Any]], *, area: str | None = None, preliminary: bool = False,
) -> str:
    """The caption's lineage sentences for one figure (its panels together) or one table; empty when nothing was recorded.

    ``area`` is the name the source handles give their area; ``preliminary``
    says a run behind the payloads disclosed preliminary data.
    """
    return str(lineage_text(payloads, area=area, preliminary=preliminary))


def lineage_text(
    payloads: Sequence[Mapping[str, Any]], *, area: str | None = None, preliminary: bool = False,
) -> LineageText:
    """``lineage``'s two sentences apart, so a caption can put the writer's sentence between them."""
    sources = [s for payload in payloads for s in recorded_sources(payload)]
    quantities = list(dict.fromkeys(
        quantity_text(str(s["quantity"])) for s in sources if isinstance(s.get("quantity"), str) and s["quantity"]
    ))
    products = list(dict.fromkeys(product for s in sources for product in source_products(s)))
    periods = [s["period"] for s in sources if isinstance(s.get("period"), Mapping)]

    what = _weather_chart(payloads) or _upper_air(payloads) or (" and ".join(quantities) if 0 < len(quantities) <= _MAX_QUANTITIES else "")
    monitors = _monitors(payloads, set(products))
    features = _features(payloads)
    if monitors is not None:
        what = f"{what} at {monitors} monitor{'s' if monitors != 1 else ''}".strip()
    elif features is not None:
        what = f"{what}, {features} polygon{'s' if features != 1 else ''}".strip(", ")
    parts = [p for p in (what, area, date_span(periods)) if p]
    first = ", ".join(parts)
    source = ""
    if products:
        marked = preliminary or any(p in PRELIMINARY_PRODUCTS for p in products)
        credit = "; ".join(product_name(p) for p in products)
        source = f"Source: {credit}{' (preliminary)' if marked else ''}."
    return LineageText(what=first[0].upper() + first[1:] + "." if first else "", source=source)


__all__ = [
    "NAMES",
    "LineageText",
    "date_span",
    "lineage",
    "lineage_text",
    "product_name",
    "quantity_text",
    "recorded_sources",
    "source_handles",
    "source_products",
]
