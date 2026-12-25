"""Ozone design values from daily maximum 8-hour averages, and how days without some event days change them.

Follows 40 CFR Part 50 Appendix U: daily values are truncated to 0.001 ppm,
the 4th highest of each of three years are averaged, and the average is
truncated to 0.001 ppm. The arithmetic is done in whole ppb, so a value such
as 0.071 is never moved across the standard by rounding.
"""
from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass

LEVEL_PPB = 70
RANK = 4
YEARS = 3


def whole_ppb(ppm: float) -> int:
    """``ppm`` truncated to 0.001 ppm, in ppb. The tolerance keeps 0.071 from reading as 70.999..."""
    return int(ppm * 1000 + 1e-6)


def nth_high(daily: Mapping[str, int], rank: int = RANK) -> int | None:
    """The ``rank``-th highest daily value, counting tied days separately; None with fewer days."""
    ordered = sorted(daily.values(), reverse=True)
    return ordered[rank - 1] if len(ordered) >= rank else None


@dataclass(frozen=True)
class DesignValue:
    """A site's 4th highs, oldest year first, and their truncated mean, in ppb."""

    years: tuple[int, ...]
    fourth_highs: tuple[int | None, ...]
    value: int | None

    @property
    def meets(self) -> bool | None:
        return None if self.value is None else self.value <= LEVEL_PPB

    @property
    def critical(self) -> int | None:
        """The highest last-year 4th high with which the design value meets the standard; None when a year is missing
        or when no value of zero or more would do."""
        first, second, _ = self.fourth_highs
        if first is None or second is None:
            return None
        highest = YEARS * (LEVEL_PPB + 1) - 1 - first - second
        return highest if highest >= 0 else None


def design_value(daily: Mapping[str, int], year: int, without: Collection[str] = ()) -> DesignValue:
    """The design value for the three years ending with ``year`` from ``daily`` (ISO date to ppb), leaving out ``without``."""
    years = tuple(range(year - YEARS + 1, year + 1))
    left_out = frozenset(without)
    highs = tuple(
        nth_high({day: v for day, v in daily.items() if day.startswith(f"{y:04d}-") and day not in left_out}) for y in years
    )
    known = [high for high in highs if high is not None]
    return DesignValue(years, highs, sum(known) // YEARS if len(known) == YEARS else None)


def rank_in(values: Collection[float], value: float) -> tuple[int, int]:
    """``value``'s rank among ``values``, 1 the highest, and how many of them equal it; tied values share the better rank."""
    return sum(other > value for other in values) + 1, sum(other == value for other in values)
