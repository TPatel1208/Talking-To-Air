"""The months a pollutant's days are compared over, by the state a monitor is in.

Ozone months are the monitoring seasons of 40 CFR Part 58, Appendix D, Table
D-3. Louisiana and Texas have a southern part monitored all year, so their
northern months are not assumed; Wisconsin's season ends on October 15.
"""
from __future__ import annotations

ALL_YEAR = (1, 12)

# State FIPS codes by season.
_STATES: dict[tuple[int, int], str] = {
    (1, 12): "04 06 08 12 15 32 35 49 72 60 66 78 22 48",
    (3, 10): "01 10 11 13 17 18 19 20 21 24 26 27 28 29 31 34 36 37 39 42 45 46 47 51 54 55",
    (3, 9): "09 25 33 38 44",
    (3, 11): "05 40",
    (4, 9): "16 23 30 50",
    (4, 10): "02",
    (5, 9): "41 53",
    (1, 9): "56",
}
OZONE_SEASONS: dict[str, tuple[int, int]] = {state: months for months, states in _STATES.items() for state in states.split()}

TABLE = "the state's ozone monitoring season today, 40 CFR Part 58, Appendix D"
SPLIT = "part of the state has a shorter ozone season, so the whole year is used"
WISCONSIN = "whole months; the state's ozone monitoring season ends on October 15, 40 CFR Part 58, Appendix D"
_NOTES = {"22": SPLIT, "48": SPLIT, "55": WISCONSIN}
NO_SEASON = "the whole year, as this pollutant has no set season"
UNKNOWN = "the whole year, as no ozone season is known for this place"


def season_of(pollutant: str, site: str) -> tuple[int, int, str]:
    """The season's first and last month at a monitor, and where that comes from."""
    if pollutant != "o3":
        return (*ALL_YEAR, NO_SEASON)
    state = site[:2]
    if state not in OZONE_SEASONS:
        return (*ALL_YEAR, UNKNOWN)
    return (*OZONE_SEASONS[state], _NOTES.get(state, TABLE))
