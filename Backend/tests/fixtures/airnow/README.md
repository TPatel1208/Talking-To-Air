# AirNow fixtures

Real AirNow replies captured on 2026-11-27 (and one on 2026-11-30) and cut down, with no API key in any file.

| File | What it is |
|---|---|
| `data_hourly_nyc_2026112515-17.json` | `/aq/data/` over New York City, 2026-11-25 15:00 to 17:00 UTC, OZONE, PM25 and NO2, `dataType=B`, `verbose=1`, `includerawconcentrations=1` |
| `data_ozone_nyc_2026112420-2026112705.json` | The same box and options, ozone only, 2026-11-24 20:00 to 2026-11-27 05:00 UTC; enough to recompute 2026-11-25's daily 8-hour maximum |
| `data_week_nyc_2026111800-2026112423.json` | A 7-day reply for OZONE, PM25, PM10, NO2, SO2 and CO, cut to one site per pollutant (PM10 had none) |
| `data_no2_nyc_2026112600-23.json` | The same box and options, NO2 only, 2026-11-26 00:00 to 23:00 UTC, captured 2026-11-30 |
| `error_invalid_key.json` | The HTTP 401 body for a bad key |
| `error_retired_service.json` | The HTTP 410 body from a retired service |
| `Monitoring_Site_Locations_V2_nyc.dat` | The site list's header and its rows in the New York City box, plus five active temporary and two Canadian rows |
| `daily_data_v2_20261125_nyc.dat` | `daily_data_v2.dat` for 2026-11-25, New York City rows only; the file has no header |
| `reportingarea_nyc.dat` | `reportingarea.dat` rows for New York and New Jersey reporting areas on 2026-11-27; no header |
