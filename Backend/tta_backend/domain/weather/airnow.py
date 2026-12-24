"""How AirNow's hourly weather rows become the shared weather variables."""
from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

# The variables AirNow's files carry, each with AirNow's parameter names, the
# preferred one first. RWS and RWD are the resultant wind some monitors report.
# BARPR is left out: its values are station pressure, not sea-level pressure.
PARAMETERS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "air_temperature": ("TEMP",),
    "dew_point": ("DEWPOINT",),
    "relative_humidity": ("RHUM",),
    "wind_speed": ("WS", "RWS"),
    "wind_direction": ("WD", "RWD"),
    "precipitation": ("PRECIP",),
    "solar_radiation": ("SRAD",),
})
RESULTANT = frozenset({"RWS", "RWD"})

_KNOT_M_PER_S = 1852 / 3600

# The unit labels of the files that convert to each variable's shared unit, with the factor.
_FACTORS: Mapping[str, Mapping[str, float]] = MappingProxyType({
    "air_temperature": {"C": 1.0},
    "dew_point": {"C": 1.0},
    "relative_humidity": {"PERCENT": 1.0},
    "wind_speed": {"M/S": 1.0, "KNOTS": _KNOT_M_PER_S},
    "wind_direction": {"DEGREES": 1.0},
    "precipitation": {"MM": 1.0},
    "solar_radiation": {"WATTS/M2": 1.0},
})

# Values outside these, in the shared unit, are not physical readings; the files
# hold fill values such as -7999. Small negative solar radiation is a sensor's
# night-time offset and is kept.
VALID_RANGES: Mapping[str, tuple[float, float]] = MappingProxyType({
    "air_temperature": (-90.0, 60.0),
    "dew_point": (-90.0, 40.0),
    "relative_humidity": (0.0, 105.0),
    "wind_speed": (0.0, 75.0),
    "wind_direction": (0.0, 360.0),
    "precipitation": (0.0, 300.0),
    "solar_radiation": (-20.0, 1500.0),
})


def in_shared_unit(variable: str, unit: str, value: float) -> float | None:
    """``value`` in the variable's shared unit, or None when the file's unit label is not one known."""
    factor = _FACTORS[variable].get(unit.strip().upper())
    return None if factor is None else value * factor


def plausible(variable: str, value: float) -> bool:
    low, high = VALID_RANGES[variable]
    return low <= value <= high


__all__ = ["PARAMETERS", "RESULTANT", "VALID_RANGES", "in_shared_unit", "plausible"]
