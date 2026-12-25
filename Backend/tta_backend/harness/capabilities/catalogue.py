"""The capabilities the harness offers, registered in a fixed order."""
from __future__ import annotations

from tta_backend.harness.capabilities import explain
from tta_backend.harness.capabilities.operations import (
    chosen_days,
    compare,
    days,
    design_values,
    event_history,
    events,
    fire_days,
    fire_ozone,
    pair,
    profile,
    ratio,
    reduce,
    wind,
)
from tta_backend.harness.capabilities.operations import group as operations_group
from tta_backend.harness.capabilities.registry import CapabilityRegistry
from tta_backend.harness.capabilities.render import (
    maps,
    monitor_map,
    polygon_map,
    profiles,
    ranked,
    tables,
    timeseries,
    upper_air,
)
from tta_backend.harness.capabilities.render import group as render_group
from tta_backend.harness.capabilities.sources import (
    airnow,
    airnow_weather,
    areas,
    ember,
    event_monitors,
    fires,
    hrrr,
    imagery,
    merra2,
    monitors,
    noaa_stations,
    satellite,
    smoke,
    spc,
    weather,
)


def build_registry() -> CapabilityRegistry:
    registry = CapabilityRegistry()
    for group in (
        areas.GROUP,
        satellite.GROUP,
        monitors.GROUP,
        airnow.GROUP,
        smoke.GROUP,
        fires.GROUP,
        ember.GROUP,
        imagery.GROUP,
        spc.GROUP,
        weather.GROUP,
        noaa_stations.GROUP,
        airnow_weather.GROUP,
        merra2.GROUP,
        hrrr.GROUP,
        operations_group.GROUP,
        render_group.GROUP,
        explain.GROUP,
    ):
        registry.add_group(group)
    for capabilities in (
        areas.CAPABILITIES,
        satellite.CAPABILITIES,
        monitors.CAPABILITIES,
        event_monitors.CAPABILITIES,
        airnow.CAPABILITIES,
        smoke.CAPABILITIES,
        fires.CAPABILITIES,
        ember.CAPABILITIES,
        imagery.CAPABILITIES,
        spc.CAPABILITIES,
        weather.CAPABILITIES,
        noaa_stations.CAPABILITIES,
        airnow_weather.CAPABILITIES,
        merra2.CAPABILITIES,
        hrrr.CAPABILITIES,
        reduce.CAPABILITIES,
        compare.CAPABILITIES,
        ratio.CAPABILITIES,
        days.CAPABILITIES,
        events.CAPABILITIES,
        chosen_days.CAPABILITIES,
        pair.CAPABILITIES,
        fire_days.CAPABILITIES,
        design_values.CAPABILITIES,
        event_history.CAPABILITIES,
        fire_ozone.CAPABILITIES,
        profile.CAPABILITIES,
        wind.CAPABILITIES,
        maps.CAPABILITIES,
        monitor_map.CAPABILITIES,
        polygon_map.CAPABILITIES,
        timeseries.CAPABILITIES,
        profiles.CAPABILITIES,
        ranked.CAPABILITIES,
        tables.CAPABILITIES,
        upper_air.CAPABILITIES,
        explain.CAPABILITIES,
    ):
        for capability in capabilities:
            registry.register(capability)
    return registry
