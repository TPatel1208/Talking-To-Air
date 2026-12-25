"""The weather variables every weather source shares: one name, one unit and one meaning each.

A source converts what its provider sends to these units, and records the
variable's key as the ``quantity`` of the handles it makes, so results from
different sources can be drawn and compared together.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True)
class WeatherVariable:
    key: str
    name: str
    unit: str
    # What the value is, in one phrase, where the name alone leaves it open.
    meaning: str = ""


_ALL = (
    WeatherVariable("air_temperature", "Air temperature", "degC", "about 2 m above ground"),
    WeatherVariable("dew_point", "Dew point", "degC", "about 2 m above ground"),
    WeatherVariable("relative_humidity", "Relative humidity", "%", "about 2 m above ground"),
    WeatherVariable("wind_speed", "Wind speed", "m/s", "near the surface, usually 10 m above ground"),
    WeatherVariable("wind_direction", "Wind direction", "degrees", "the direction the wind blows from, clockwise from true north"),
    WeatherVariable("eastward_wind", "Eastward wind", "m/s", "10 m above ground, positive towards the east"),
    WeatherVariable("northward_wind", "Northward wind", "m/s", "10 m above ground, positive towards the north"),
    WeatherVariable("sea_level_pressure", "Sea-level pressure", "hPa"),
    WeatherVariable("precipitation", "Precipitation", "mm", "the amount that fell in each hour"),
    WeatherVariable("solar_radiation", "Solar radiation", "W/m^2", "downward shortwave at the surface"),
    WeatherVariable("cloud_cover", "Cloud cover", "%", "fraction of the sky"),
    WeatherVariable("mixing_height", "Mixing height", "m", "planetary boundary layer height above ground"),
    WeatherVariable("temperature_850hpa", "Temperature at 850 hPa", "degC"),
    WeatherVariable("height_850hpa", "Height of the 850 hPa surface", "m"),
    WeatherVariable("eastward_wind_850hpa", "Eastward wind at 850 hPa", "m/s", "positive towards the east"),
    WeatherVariable("northward_wind_850hpa", "Northward wind at 850 hPa", "m/s", "positive towards the north"),
    WeatherVariable("height_500hpa", "Height of the 500 hPa surface", "m"),
    WeatherVariable("surface_pressure", "Surface pressure", "hPa", "at the ground, not reduced to sea level"),
)
VARIABLES: Mapping[str, WeatherVariable] = MappingProxyType({v.key: v for v in _ALL})

# An angle: 350 and 10 degrees average to 0, not 180, so it takes no ordinary mean or spread.
CIRCULAR = frozenset({"wind_direction"})


def weather_name(quantity: str) -> str:
    """A weather variable as titles and captions print it; any other name as it is."""
    return VARIABLES[quantity].name if quantity in VARIABLES else quantity


# Averaged as they are, and combined into a wind only as means.
WIND_COMPONENTS = frozenset({"eastward_wind", "northward_wind", "eastward_wind_850hpa", "northward_wind_850hpa"})


@dataclass(frozen=True)
class WeatherSource:
    """The facts an agent compares when it chooses where to get weather from. They state
    what a source is, never which source to prefer."""

    group: str  # the capability group, such as "sources.hrrr"
    product: str  # as handles and references name it
    kind: str  # "station measurements" or "model"
    variables: tuple[str, ...]
    outputs: str
    coverage: str
    resolution: str
    record: str
    latency: str
    limits: str
    access: str  # the connector it needs, or none
    caveats: str

    def __post_init__(self) -> None:
        unknown = [v for v in self.variables if v not in VARIABLES]
        if unknown:
            raise ValueError(f"unknown weather variables: {', '.join(unknown)}")


__all__ = ["CIRCULAR", "VARIABLES", "WIND_COMPONENTS", "WeatherSource", "WeatherVariable", "weather_name"]
