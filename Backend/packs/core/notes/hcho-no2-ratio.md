---
id: hcho-no2-ratio
title: The HCHO/NO2 ratio hints at what limits ozone
quantities:
  - hcho_total_column
  - no2_tropospheric_column
  - hcho_no2_ratio
---
The formaldehyde to NO2 column ratio (FNR, operations.ratio) is a screening indicator of ozone sensitivity: low suggests VOC-limited, high NOx-limited. It describes columns, not surface air, and is not a regulatory finding.

Use several weeks of May to October data with hours="midday", and pass both grids as retrieved, not averaged, so scans are paired. It divides the means: a mean of ratios is ruled by near-zero NO2. One day's ratio is mostly noise.

TEMPO formaldehyde is noisy: in a 2023 New York area campaign version 3 correlated 0.41 with Pandora and 0.02 with aircraft. This app uses V04, which those figures do not cover.

Class thresholds vary by city (transitional 3.2 to 4.1 over seven US cities, 4.1 to 5.0 in Los Angeles, 2.6 to 3.5 in Houston) and were set with OMI. Give classes only when asked, and name the source.
