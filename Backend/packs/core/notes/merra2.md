---
id: merra2
title: MERRA-2 is a coarse model reanalysis published monthly
datasets:
  - MERRA2_SLV
  - MERRA2_FLX
  - MERRA2_RAD
---
MERRA-2 is a NASA model reanalysis: a weather model kept close to observations. Its values are modelled, so never call them measured or observed. A cell is 0.5 by 0.625 degrees, about 56 by 53 km at 40 degrees north, and holds one value for all its terrain, coast and city: it can differ from a station inside it, and local extremes are smoothed. A small area gets the value of the cell or cells it touches, not a local value. Each value is an average over one UTC hour, stamped at the half hour, and a UTC day is not a local day. Months are published whole, 2 to 4 weeks after they end, so recent dates are missing because they are not out yet. MERRA-2 has no quality flags, so no quality screening applies. Mixing height is the model's own estimate and is defined differently in other models.
