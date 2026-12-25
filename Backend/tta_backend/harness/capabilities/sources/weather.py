"""What the weather sources are, side by side, so an agent can choose between them.

Nothing here chooses: each source is retrieved by its own capabilities.
"""
from __future__ import annotations

from dataclasses import asdict
from typing import Any, Literal

from pydantic import Field, JsonValue

from tta_backend.domain.weather.variables import VARIABLES
from tta_backend.harness.capabilities.call import Call
from tta_backend.harness.capabilities.definition import Capability, Params
from tta_backend.harness.capabilities.registry import Group
from tta_backend.harness.capabilities.result import CapabilityResult
from tta_backend.harness.capabilities.sources import airnow_weather, hrrr, merra2, noaa_stations

SOURCES = (
    noaa_stations.WEATHER_SOURCE,
    airnow_weather.WEATHER_SOURCE,
    merra2.WEATHER_SOURCE,
    hrrr.WEATHER_SOURCE,
)

GROUP = Group(
    name="sources.weather",
    description=(
        "Compare the weather sources (wind, temperature, humidity, mixing height and more): "
        + "; ".join(f"{s.product} ({s.group}, {s.kind})" for s in SOURCES)
        + ". Only the upper-air-map workflow retrieves weather, from HRRR, and no source is picked automatically: explore, using the source the user names or one you choose, named in the objective."
    ),
    notes=(
        "Weather comes from several independent sources and nothing picks one for you: "
        + "; ".join(f"{s.group} is {s.product}, {s.kind}, {s.resolution}" for s in SOURCES)
        + ". Choose by what the question needs: measured or modelled, a point or a map, the variables, the dates, "
        "and the detail. list_sources gives each one's variables, coverage, record, delay, limits and caveats. "
        "Use the source the user names. Use more than one when comparing them helps, such as checking a model "
        "against a station. If a source cannot serve the request you may choose another, but say in your answer "
        "which source you used and why. Never present a model value as a measurement. "
        "wind_direction is an angle and has no ordinary mean: use operations.mean_wind for a station's average wind, "
        "and operations.wind_from_components for a map from the averaged eastward and northward wind."
    ),
)


class ListSourcesParams(Params):
    variable: Literal[tuple(VARIABLES)] | None = Field(  # type: ignore[valid-type]
        default=None, description="Only the sources that have this weather variable.",
    )


async def _list_sources(call: Call[ListSourcesParams]) -> CapabilityResult:
    wanted = call.params.variable
    listed = [s for s in SOURCES if wanted is None or wanted in s.variables]
    facts: list[JsonValue] = [{k: v for k, v in asdict(s).items() if k != "variables"} for s in listed]
    # Each variable is written once, with the sources that have it, to stay under the result size limit.
    variables: dict[str, JsonValue] = {
        v.key: f"{v.unit}: "
        + ", ".join(s.group.removeprefix("sources.") for s in listed if v.key in s.variables)
        for v in VARIABLES.values() if wanted is None or v.key == wanted
    }
    return CapabilityResult(status="done", values={"sources": facts, "variables": variables, "calls": "One variable per call."})


list_sources = Capability(
    name="sources.weather.list_sources",
    description="List every weather source with its variables, coverage, resolution, record, delay, limits and caveats, to choose between them.",
    params=ListSourcesParams,
    output_kind=None,
    label="Comparing weather sources",
    method="The available weather sources were listed.",
    retrieves=False,
    retry_safe=True,
    run=_list_sources,
)

CAPABILITIES: tuple[Capability[Any], ...] = (list_sources,)
