"""How a report prints a value and its unit, for the document layer and the section writer alike.

A finding prints as ``printed_finding`` gives it: a number at its
pollutant's reporting decimals when one is known, a date or a list of dates
as prose, a unit that only says "this is a count" or "this is a date" left
out, and square and cubic units with superscripts. A date in a table cell
prints short, as "Jun 3, 2024" (``table_date``).
"""
from __future__ import annotations

import datetime
import math
import re
from collections.abc import Sequence
from decimal import ROUND_HALF_UP, Decimal

from tta_backend.datasets.standards import load_standards, truncate_to_reporting_precision

# Units that only say a value is a count; the sentence around it supplies the noun.
COUNT_UNITS = frozenset({"count", "counts", "number", "#", "n"})
# Units that only say a value is a date.
DATE_UNITS = frozenset({"date", "dates"})
# Units that say a value is a day, which a date value already says.
DAY_UNITS = frozenset({"day", "days"})

_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_MICROGRAMS = re.compile(r"[uµμ]g/m3\b", re.IGNORECASE)
_AREA_VOLUME = re.compile(r"\b(k?m|cm|mm)([23])\b")
_SUPERSCRIPTS = {"2": "²", "3": "³"}


# Computed quantities whose id does not read as words.
_QUANTITY_NAMES = {
    "hcho_no2_ratio": "HCHO/NO2 ratio",
    "fire_ozone_impact": "Modelled fire impact on ozone",
    "foreign_fire_ozone_impact": "Modelled foreign fire impact on ozone",
    "modelled_ozone": "Modelled ozone with fires",
}
# One of them, or its change between two grids, as a quantity or as a variable name.
_COMPUTED = re.compile(rf"({'|'.join(_QUANTITY_NAMES)})(?:[ _](difference|percent[ _]change))?")


def quantity_name(quantity: str) -> str:
    """A computed quantity, or its difference or percent change, as titles, legends and captions print it;
    any other name as it is."""
    match = _COMPUTED.fullmatch(quantity)
    if match is None:
        return quantity
    change = f" {match[2].replace('_', ' ')}" if match[2] else ""
    return f"{_QUANTITY_NAMES[match[1]]}{change}"


def unit_key(unit: str) -> str:
    """A unit compared loosely: case, spaces, micro signs and superscripts 2 and 3 ignored."""
    return (
        unit.strip().lower().replace("µ", "u").replace("μ", "u").replace("³", "3").replace("²", "2").replace(" ", "")
    )


def plain_number(value: float) -> str:
    """A float with no pollutant behind it.

    From a million up, the whole number with thousands grouped, so no
    integer digit is lost (1234567.0 is "1,234,567"). Below that, whole
    numbers print without decimals; from 1, two decimals; from 0.001 to 1,
    three significant figures; trailing zeros dropped. Below 0.001, three
    significant figures in scientific form.
    """
    if value == 0:
        return "0"
    size = abs(value)
    if size >= 1e6:
        return f"{value:,.0f}"
    if size < 1e-3:
        return f"{value:.3g}"
    if value.is_integer():
        return str(int(value))
    places = 2 if size >= 1 else 2 - math.floor(math.log10(size))
    return f"{value:.{places}f}".rstrip("0").rstrip(".")


def format_value(value: float | int | str, pollutant: str | None) -> str:
    """A value as printed: truncated to the pollutant's reporting decimals when there is one."""
    if isinstance(value, str) or isinstance(value, bool):
        return str(value)
    if pollutant is not None:
        decimals = load_standards()[pollutant].decimals
        # "+ 0.0" turns a negative zero, which a tiny negative truncates to, into zero.
        return f"{truncate_to_reporting_precision(pollutant, float(value)) + 0.0:.{decimals}f}"
    if isinstance(value, int):
        return str(int(value))
    return plain_number(value)


def finding_number(value: float | int, pollutant: str | None) -> str:
    """A finding's number: at the pollutant's reporting decimals when there is one; otherwise a float from
    1,000 up as a whole number, halves rounded away from zero, with thousands grouped ("138,941"), an
    integer from 10,000 up grouped ("12,345"), and smaller values as ``format_value`` prints them."""
    if pollutant is None and not isinstance(value, bool):
        if isinstance(value, int) and abs(value) >= 10_000:
            return f"{value:,}"
        if isinstance(value, float) and abs(value) >= 1_000:
            return f"{int(Decimal(repr(value)).quantize(Decimal(1), rounding=ROUND_HALF_UP)):,}"
    return format_value(value, pollutant)


def parse_dates(value: str) -> list[datetime.date] | None:
    """The ISO dates a value holds, alone or as a comma list; None when any part is not one."""
    parts = [part.strip() for part in value.split(",")]
    if not parts or not all(_ISO_DATE.fullmatch(part) for part in parts):
        return None
    try:
        return [datetime.date.fromisoformat(part) for part in parts]
    except ValueError:
        return None


def _joined(items: Sequence[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def prose_date(day: datetime.date) -> str:
    """A day as "June 3, 2024"."""
    return f"{day:%B} {day.day}, {day.year}"


_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_ISO_MINUTE = re.compile(r"(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2})")


def short_date(day: datetime.date) -> str:
    """A day as a table cell prints it: "Jun 3, 2024"."""
    return f"{_MONTHS[day.month - 1]} {day.day}, {day.year}"


def table_date(value: str) -> str | None:
    """An ISO date ("2024-06-03") as "Jun 3, 2024", or a date and minute ("2024-06-03 14:00") as
    "Jun 3, 2024 14:00"; None when ``value`` is neither."""
    text = value.strip()
    minute = _ISO_MINUTE.fullmatch(text)
    day_text, time = (minute.group(1), minute.group(2)) if minute else (text, None)
    if not _ISO_DATE.fullmatch(day_text):
        return None
    try:
        day = datetime.date.fromisoformat(day_text)
    except ValueError:
        return None
    return f"{short_date(day)} {time}" if time else short_date(day)


def prose_dates(days: Sequence[datetime.date]) -> str:
    """Days in order, each once, as prose: "June 3, 4 and 20, 2024", "June 30 and July 2, 2024", and every
    day with its year when they span years: "December 31, 2023 and January 2, 2024"."""
    ordered = sorted(set(days))
    if len({day.year for day in ordered}) > 1:
        return _joined([prose_date(day) for day in ordered])
    items: list[str] = []
    month: int | None = None
    for day in ordered:
        items.append(f"{day:%B} {day.day}" if day.month != month else str(day.day))
        month = day.month
    return f"{_joined(items)}, {ordered[-1].year}"


def printed_unit(unit: str) -> str:
    """A unit as printed: squares and cubes as superscripts ("km²", "µg/m³")."""
    unit = _MICROGRAMS.sub("µg/m³", unit)
    return _AREA_VOLUME.sub(lambda m: m.group(1) + _SUPERSCRIPTS[m.group(2)], unit)


def shown_unit(value: float | int | str, unit: str | None) -> str:
    """The unit as it prints after ``value``; empty when it prints none: no unit, a count unit, or a date
    unit after a date."""
    if not unit or not unit.strip():
        return ""
    key = unit.strip().lower()
    if key in COUNT_UNITS:
        return ""
    if isinstance(value, str) and parse_dates(value) is not None and key in DATE_UNITS | DAY_UNITS:
        return ""
    return printed_unit(unit.strip())


def printed_finding(value: float | int | str, unit: str | None, pollutant: str | None = None) -> str:
    """A finding as a document prints it: its value, then its unit as ``shown_unit`` gives it.

    A date or a comma list of ISO dates prints as prose; any other text as
    it is; a number as ``finding_number`` prints it.
    """
    if isinstance(value, str):
        days = parse_dates(value)
        text = prose_dates(days) if days is not None else value
    else:
        text = finding_number(value, pollutant)
    suffix = shown_unit(value, unit)
    return f"{text} {suffix}" if suffix else text


__all__ = [
    "COUNT_UNITS",
    "DATE_UNITS",
    "DAY_UNITS",
    "finding_number",
    "format_value",
    "parse_dates",
    "plain_number",
    "printed_finding",
    "printed_unit",
    "prose_date",
    "prose_dates",
    "quantity_name",
    "short_date",
    "shown_unit",
    "table_date",
    "unit_key",
]
