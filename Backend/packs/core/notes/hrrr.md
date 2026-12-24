---
id: hrrr
title: HRRR is a model analysis, and its wind and mixing height are not measurements
datasets:
  - NOAA HRRR
---
HRRR is NOAA's hourly 3 km weather model for the continental US. Its analyses start from observations but are modelled, so never call them measured or observed. Each value describes a 3 km cell at the top of a UTC hour: it can differ from a station in that cell, above all for light winds, sea breezes, valleys, clouds and storms. Mixing height is the model's own boundary layer height above ground, and other models and instruments define it differently; it is low at night and usually peaks in the afternoon, so compare the same hours. A daily mean mixing height blends both. Solar radiation is a value at the hour, not an hourly mean. Over high ground, sea-level pressure and 850 hPa temperature are extrapolated below ground. The model changed in July 2018 and December 2020, so a shift across those dates may be the model, not the weather.
