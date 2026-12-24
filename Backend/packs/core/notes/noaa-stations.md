---
id: noaa-stations
title: NOAA station weather is measured at one spot, often an airport
datasets:
  - NOAA NCEI hourly stations
---
These are measurements at single stations, mostly airports, not an average over an area, and local terrain, coasts and buildings can make them differ from a nearby air monitor. They come from NOAA NCEI's GHCNh and run about 2 to 3 days behind; recent months have had fewer quality checks and can change. Wind direction is where the wind blows from; a calm hour has speed 0 and no direction. Relative humidity is computed from temperature and dew point. Dry hours are set to 0 only where a raw US METAR shows it; any other missing precipitation hour is not dry, and a mean over the hours present is not the period's mean. Times are observation times in UTC, often a few minutes before the hour; a METAR 1-hour precipitation amount is for the hour ending then.
