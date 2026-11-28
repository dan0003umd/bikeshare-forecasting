# Dashboard redesign status

## Completed

* Preserved the pre-redesign `template.html`, `build_dashboard.py`, and
  `index.html` in `archive/dashboard_v1/` before editing.
* Rebuilt `dashboard/index.html` with `python dashboard/build_dashboard.py
  --predictions-dir data/predictions --returns-predictions-dir
  data/predictions/returns --out dashboard/index.html`.
* Updated `dashboard/build_dashboard.py` to schema-check `ts_utc` and apply a
  Parquet read filter strictly before `2026-01-01T00:00:00Z`; no 2026 weather
  rows are admitted. The optional `--test-dir` result-score concatenation is
  now wholly in memory and no longer writes `_combined_test.csv`.
* Added build-time raw-quantile diagnostics and 19-level empirical calibration
  for every saved row-level validation forecast. The embedded payload now also
  carries station count, quantile levels, and featured-week UTC timestamps.
* Reworked `dashboard/template.html` into an offline presentation dashboard:
  left rail/hash views, responsive Forecast/Scoreboard/Calibration/Test views,
  data-derived four-card KPI row, map graticule/scale/north arrow, station
  search, score/coverage plots, calibration plot, presenter shortcuts, and
  scores-only unavailable-model handling.
* Added `tests/test_dashboard_build.py`, which uses real saved artifacts and
  checks offline output, empty default test payloads, source isolation from the
  locked test directory, score equality, KPI precision logic, and embedded
  weather timestamps.

## Quantile cross-check

The new build reports XGBoost negative quantiles in **41.0%** of rows and
crossing adjacent quantile pairs in **8.0%** of pairs. These match the interim
report values exactly. The figures are computed from
`data/predictions/xgboost_shared_quantile_validation_2025.parquet`, not typed
into the template.

## Verification

* Generator rebuild: passed. All four available Checkout prediction files
  passed their raw pinball checks against saved CSV metrics.
* JavaScript syntax: passed after extracting the inline script and running
  `node --check` on it.
* `python -m pytest tests/test_dashboard_build.py`: not runnable because the
  system Python (`D:\Python\python.exe`) has no `pytest` installed.
* `./.venv/Scripts/python.exe dashboard/build_dashboard.py ...`: Windows
  Application Control blocks the environment's pandas DLL import. No
  dependency or security change was attempted.
* Full pytest suite: attempted with `./.venv/Scripts/python.exe -m pytest`.
  It produced no pytest output for several minutes (the launcher process was
  idle while its Python child consumed CPU), so the two processes started for
  this command were stopped. This is incomplete, not a passing result.

## Screenshots

No screenshots were produced. Edge headless was invoked for the requested
`file:///.../dashboard/index.html#forecast/checkouts` capture, including an
isolated dashboard-local profile retry, but Windows denied Edge sandbox/profile
access before capture. The browser emitted platform `Access is denied` errors;
there was no dashboard `CONSOLE ERROR` or `Uncaught` message to report because
the page never reached capture. `dashboard/_shots/` remains available for the
requested screenshot paths once headless Edge can run on the presentation host.

## Still to verify on a capable host

Run the dashboard test file and full pytest suite from an environment where
pandas and pytest load, then capture these views at 1920x1080 and 1366x768:

* `#forecast/checkouts`
* `#scoreboard/checkouts`
* `#calibration/checkouts`
* `#scoreboard/returns`
* `#test/checkouts/test`
