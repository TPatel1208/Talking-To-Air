"""How a document prints a number: at a pollutant's reporting decimals when one is known, plainly otherwise."""
from __future__ import annotations

import math

from tta_backend.datasets.standards import load_standards, truncate_to_reporting_precision


def unit_key(unit: str) -> str:
    """A unit compared loosely: case, spaces, micro signs and superscript 3 ignored."""
    return unit.strip().lower().replace("µ", "u").replace("μ", "u").replace("³", "3").replace(" ", "")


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


__all__ = ["format_value", "plain_number", "unit_key"]
