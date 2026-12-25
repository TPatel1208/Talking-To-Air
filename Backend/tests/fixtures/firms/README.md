# NASA FIRMS fixtures

**Constructed, not captured.** No MAP_KEY was available, so no reply here came from FIRMS. The columns follow the
attribute tables FIRMS publishes; the rows are invented. Replace them with cut-down real replies once a key is at hand.

| File | Stands for |
|---|---|
| `availability.csv` | `/api/data_availability/csv/[MAP_KEY]/ALL` |
| `viirs_nrt.csv` | `/api/area/csv/[MAP_KEY]/VIIRS_NOAA20_NRT/...`, one day |
| `viirs_sp.csv` | The same for `VIIRS_SNPP_SP`, which adds `type` |
| `modis_nrt.csv` | The same for `MODIS_NRT` |

Not confirmed against a real reply:

- The availability header (`data_id,min_date,max_date`) and whether that service refuses a bad key.
- Whether VIIRS confidence is `l`/`n`/`h` or a word; both are read.
- Whether `acq_time` keeps its leading zeros; both forms are read.
- The satellite codes. The VIIRS satellite is taken from the source asked for, not from this column.
- The text and HTTP status for a bad key and for a key over its limit. `Invalid MAP_KEY.` with HTTP 200 is assumed.
- That no detections gives the header alone. An empty body is treated as an error, never as no fires.
- Which source lists today, and how soon.
