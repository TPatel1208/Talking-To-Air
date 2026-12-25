# EPA EMBER fixtures

`june.npz` holds bytes captured from EPA's public bucket (`https://epa-ember.s3.amazonaws.com/`), cut down:

- `{year}_{run}_header`: the file's whole NetCDF header, unchanged. Every run for 2023 and 2025, the base run for
  2021, 2022 and 2024.
- `{year}_{run}_days`: modelled 8-hour ozone in ppb, unchanged, for rows 70-104 and columns 108-149 of the model grid,
  from Ohio and Virginia to Maine. Days are 2023-06-06 to 08 and 2025-06-05 to 06.

`tests/ember_fixture.py` serves these as range requests on the full files. Cells outside the window are served as
the file format's missing value; the days captured hold none.
