"""The one ``render`` group every render module registers its capabilities under."""
from __future__ import annotations

from tta_backend.harness.capabilities.registry import Group

GROUP = Group(
    name="render",
    description="Draw handles you already have as a map, monitor map, time series, vertical profile or table.",
    notes=(
        "Every render capability takes handle ids, stores one chart or table for the user and returns its id in "
        "charts with a short summary (map and monitor_map with by_day store one per day); it makes no new data handle and never retrieves. Rendering works on the "
        "handle's kind, not where it came from. "
        "map draws a grid; a grid with a time axis is shown as its time mean, and the result says so; by_day draws "
        "one map per day instead, for daily panels of one figure. Give map a readable title naming the quantity, "
        "place and dates; with by_day leave the date out, as each map's day is added. Add points "
        "(such as monitor locations) and polygons (such as smoke extent) to carry them in the chart data as "
        "overlays. Use style=diverging for a difference, so zero is the centre of the colour scale. "
        "Give map a palette only when the user asks for colours (cividis suits colour-blind readers). "
        "Give maps to be compared the same vmin and vmax. To recolour a map, draw its grid again. "
        "monitor_map maps monitors that carry a value, each given its pollutant's AQI category and colour: pass "
        "points with a value, or a monitor summary or exceedance table (site_id, name, lat, lon, value, unit), "
        "whose rows are reduced to one value per site with stat=max (default) or mean; give pollutant when the "
        "input's quantity does not name it; by_day draws one map per day of a table with a date column. "
        "timeseries puts one or several series handles on one chart, one line per series line; lines in a second "
        "unit get a second y axis, and three or more units are refused. "
        "polygon_map draws polygons handles (such as smoke extent), points, or both when there is no grid; an empty "
        "layer is drawn as none, with a disclosure. Fire detections are coloured by time since detection. "
        "upper_air_map draws an 850 hPa weather chart at one time from grids of temperature_850hpa, height_850hpa and "
        "the two 850 hPa wind parts, all from one source: temperature in colour, height contours, wind barbs, and highs "
        "and lows; add surface_pressure to blank high ground. "
        "profile draws the table operations.vertical_profile makes. "
        "table shows a table handle, cut to max_rows with a disclosure. "
        "Disclosures say what the chart data holds; repeat them to the user. "
        "A refusal names its reason (wrong_dims, no_values, missing_columns, mixed_units, unknown_pollutant, "
        "unit_mismatch, too_many_units, too_many_lines, not_a_profile, palette_style, bad_range, off_centre_range, no_layers, "
        "wrong_quantity, several_sources, grids_differ, choose_time, no_such_time, times_differ, "
        "no_days, too_many_days): do not retry it "
        "with the same inputs."
    ),
)
