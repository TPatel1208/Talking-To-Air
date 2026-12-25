"""The one ``operations`` group every operations module registers its capabilities under."""
from __future__ import annotations

from tta_backend.harness.capabilities.registry import Group

GROUP = Group(
    name="operations",
    description="Compute on handles you already have: reduce over time or area, statistics, per-line summaries, differences, HCHO/NO2 ratio, peaks, "
    "averages over chosen days, thresholds, monitor pairing, mean wind.",
    notes=(
        "Every operation takes handle ids and returns a new handle with a small summary; it never retrieves data. "
        "aggregate_time turns a grid with a time axis into one map (mean, median, max, min or std per cell). "
        "regional_series turns a grid with a time axis into a series of the area statistic at each time step; "
        "the mean is area-weighted. statistic gives one number for a grid or a series, with the spread of the "
        "values (a standard deviation across cells or values, not an uncertainty of the number) and their count. "
        "difference takes grids a and b on the same grid cells and returns b minus a, absolute or percent, with the "
        "mean, min, max, where the max is, and the fraction of cells paired in its summary; grids are not "
        "regridded, and two products are compared only with a disclosure naming both; use over=one_period when "
        "both should cover the same dates. "
        "ratio maps HCHO/NO2, a screening indicator of whether ozone formation is NOx- or VOC-sensitive; use it when "
        "that question comes up. Get both inputs with sources.satellite.get_data (quantity hcho_total_column, then "
        "no2_tropospheric_column) for the same area handle and the same dates, ideally several warm-season weeks, and "
        "pass them as retrieved, not averaged, so scans are paired. TEMPO works; OMI's two grids do not line up. "
        "hours=midday keeps early-afternoon scans; classes are given only for a threshold set you name. "
        "line_summary gives a table of one row per line of a series, such as one per monitor: its minimum, mean "
        "and maximum, with each day's value as a column for a daily series of up to a month. "
        "daily_peak lists each day's highest value, when and where; use it to find the worst or cleanest days, which "
        "highest_days and lowest_days give in order as date=value; for a whole city or region from "
        "several monitors use across=mean, and say which was used. average_days averages any hourly or daily data over days you name, such as the worst days, and over other "
        "days to compare with, in one call: use it to ask what weather went with high days. Its days are local, as "
        "monitors' days are, so fetch hourly data for one UTC day more on each side; for wind give the speed series "
        "with its direction; mixing height is best compared over afternoon hours (start_hour and end_hour). "
        "threshold lists what is above a level you give "
        "(compared as given) or a pollutant's NAAQS level (values truncated to the reporting precision first, as "
        "for the AQI); it does not compute the standard's form. "
        "pair_with_monitors takes a satellite grid, daily ground readings and the monitors' locations (from "
        "sources.monitors.find): at each monitor's nearest cell it pairs the satellite's daily value with the "
        "monitor's reading for that day, and gives the correlation r and paired days per monitor and pooled; "
        "only the pairs of satellite quantity and pollutant it lists are accepted, and the units differ, so there "
        "is no bias. "
        "Wind: wind_from_components (grids) and wind_series_from_components (series) turn eastward and northward wind "
        "into speed or direction. mean_wind averages a wind_speed and wind_direction series properly. Direction is an "
        "angle, so every other operation refuses it. For a map of the average wind, run aggregate_time on each "
        "component first, then wind_from_components; its speed is then that of the average wind, which is lower than "
        "the average of the hourly speeds. "
        "A refusal names its reason (unit_mismatch, unit_missing, variable_mismatch, grid_mismatch, "
        "disjoint_periods, empty_overlap, no_time_axis): do not retry it with the same inputs. "
        "insufficient_evidence means too little valid data survived masking, or too few cells pair. "
        "Results of one operation can be passed to another."
    ),
)
