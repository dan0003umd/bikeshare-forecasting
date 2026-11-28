# Dashboard audit

Audit date: 2026-11-24. This was a source-and-artifact audit only: no dashboard
generator, browser, tests, training, scoring, or 2026 test-data command was run.

## 1. Structure

`dashboard/` currently contains:

| Path | Size | Purpose |
|---|---:|---|
| `dashboard/build_dashboard.py` | 16,024 bytes | Python generator |
| `dashboard/template.html` | 43,429 bytes | HTML/CSS/JavaScript template |
| `dashboard/index.html` | 1,960,133 bytes | Generated, self-contained dashboard artifact |
| `dashboard/README.md` | 760 bytes | Build and usage instructions |

`index.html` is built, not hand-written: `build_dashboard.py` reads
`dashboard/template.html`, replaces its `__DATA__` marker with serialized JSON,
and writes the output specified by `--out` (default `dashboard/index.html`). The
README gives the build command:

```powershell
python dashboard/build_dashboard.py --predictions-dir data/predictions --returns-predictions-dir data/predictions/returns --out dashboard/index.html
```

The page uses inline HTML, CSS, vanilla JavaScript, and inline SVG. It has no
front-end framework and no `<script src>`, stylesheet `<link>`, `fetch`,
`XMLHttpRequest`, or CDN URL. It should therefore be usable offline via
`file://`; the README explicitly says to open `dashboard/index.html` directly.
That behavior was not browser-smoke-tested in this audit. Font stacks are
`"Franklin Gothic Medium", "Arial Narrow", Arial, sans-serif`; `Georgia,
"Times New Roman", serif`; and `Consolas, "Courier New", monospace`.

## 2. Data flow

The generator embeds all selected data as `var DATA = {...}` in `index.html`.
The page makes no runtime request for local or network files. Its top-level data
keys are `stations`, `weeks`, `tempUnit`, `targets`, and `test`.

`targets.checkouts` and `targets.returns` each have `scores`, `pairs`,
`forecasts`, `pinball`, and `actual`. Score records use `pinball`, `crps`,
`cov90`, `mae`, and `n`; bootstrap records use `a`, `b`, `d`, `lo`, and `hi`.
Station records use `id`, `name`, `lat`, `lon`, and `cap`. Week records use
`label`, `short`, `days`, `hours`, `events`, `temp`, and `rain`. Forecast and
actual station-week arrays are base64-encoded, rather than represented as CSV
rows in the page.

### Files read by `dashboard/build_dashboard.py`

| File/path or pattern | Schema / keys read | Rows | Size | Current dashboard use |
|---|---|---:|---:|---|
| `data/processed/station_metadata_mapping.csv` | `station_id`, `capacity`, `lat`, `lon` | 50 | 1,691 bytes | Builds the selected-station table |
| `data/processed/station_info.csv` | `station_id`, `name`, `short_name`, `lon`, `lat`, `region_id`, `capacity`, `rental_uris`, `rental_methods`, `has_kiosk`, `station_type`, `external_id`, `electric_bike_surcharge_waiver`, `eightd_station_services`, `eightd_has_key_dispenser` | 871 | 244,965 bytes | Maps selected `short_name` values to names |
| `data/processed/weather_hourly.parquet` | reads `ts_utc`, `temperature_2m`, `precipitation` (file also contains `wind_speed_10m`) | 32,880 | 379,209 bytes | Chooses/display featured 2025 weather weeks |
| `data/external/events.csv` | `date`, `event_type`, `event_flag`, `verified`, `source` | 317 | 55,718 bytes | Labels events and chooses featured weeks |
| `reports/interim_evidence/results_validation_2025.csv` | `model`, `pinball_loss`, `crps`, `coverage_90`, `median_mae`, `n_observations`, `validation_days`, `stations`, `rows`, `dst_or_non24_rows_excluded`, `excluded_warmup_rows`, `fit_minutes`, `time_budget_reached` | 12 | 1,924 bytes | Checkout validation scoreboard/KPIs/findings |
| `reports/returns_evidence/results_validation_2025.csv` | same columns | 6 | 1,051 bytes | Returns validation scoreboard/KPIs/findings |
| `reports/interim_evidence/paired_bootstrap_validation_2025.csv` | `comparison`, `model_a`, `model_b`, `metric`, `difference_a_minus_b`, `ci95_low`, `ci95_high`, `days`, `bootstrap_draws`, `ci_includes_zero` | 17 | 3,437 bytes | Checkout comparison badges/findings |
| `reports/returns_evidence/paired_bootstrap_validation_2025.csv` | same columns | 12 | 2,430 bytes | Returns comparison badges/findings |
| `data/predictions/seasonal_naive_rolling_8week_validation_2025.parquet` | `station_id`, `ts_utc`, `actual`, `q05` ... `q95` (19 quantile columns) | 435,600 | 7,484,694 bytes | Checkout row-level forecast arrays |
| `data/predictions/xgboost_shared_quantile_validation_2025.parquet` | same 22 columns | 435,600 | 42,309,582 bytes | Checkout row-level forecast arrays |
| `data/predictions/hf_transformer_daily_embed_noweather_validation_2025.parquet` | same 22 columns | 435,600 | 5,670,252 bytes | Checkout row-level forecast arrays |
| `data/predictions/hf_transformer_daily_embed_observed_weather_oracle_validation_2025.parquet` | same 22 columns | 435,600 | 6,070,466 bytes | Checkout row-level forecast arrays |

The configured but currently missing forecast patterns are
`lstm_quantile*validation_2025.parquet` (with `lstm*validation_2025.parquet`
fallback), `hf_transformer_daily_embed_forecast_weather_lead1*validation_2025.parquet`
(with `*forecast_weather*validation_2025.parquet` fallback), all Returns
prediction files under `data/predictions/returns/`, and their matching files
for any missing model. Thus the page has validation scores for all reported
models but row-level Checkouts forecasts for four models and no row-level
Returns forecasts.

The optional `--test-dir` path is different: only when supplied does the
generator read `results_test_2026_*.csv` score files and place score records in
`DATA.test`. It does not use a test prediction/label parquet in that branch.
The current generated `index.html` has empty `test.checkouts` and
`test.returns` objects.

## 3. Features and current status

Statuses below are from source/artifact inspection, not an interactive browser
test.

| Control or view | Status | Current behavior/data source |
|---|---|---|
| Checkouts tab | Partially working | Validation scoreboards work; four row-level model files back the chart/map for selected featured weeks. LSTM and forecast-weather options are marked not loaded. |
| Returns tab | Partial | `reports/returns_evidence` scores and bootstrap comparisons are embedded, so the scoreboard/KPIs/findings render. There are no Returns forecast files or actual arrays, so the chart/map forecast interaction states that row-level Returns forecasts are not in this build. |
| Validation 2025 tab | Working for loaded data | Uses the four score/paired-result CSVs and the four available Checkout prediction parquets above. |
| Test 2026 tab | Placeholder/locked | `DATA.test` is empty. It displays the locked-state message: “The 2026 test has not been run. One run at frozen commit, checkouts and returns scored separately.” It has no test chart or label data. |
| Week picker | Working where row-level forecasts exist | Selects one of four generated 168-hour featured 2025 weeks; disabled for Test and unavailable-row targets. |
| Focus A / Compare B | Partial | Dropdowns and chart comparison are implemented. Unavailable forecast models are disabled; loaded Checkout models can be compared. |
| Station map | Partial | Implemented SVG map uses the 50 selected stations, lat/lon, capacity-sized points, and current station-week pinball color. It has no useful forecast layer for Returns or Test. |
| Search | Working in source | Searches station `name` and `id`, shows up to six results, and Enter selects the first result. |
| Departure board | Working for validation / locked for test | Sorts saved scores, shows Pinball/CRPS/90% coverage/median MAE and comparison status. Test is the locked message above. |
| Weather panel | Working for featured validation weeks | Uses embedded 2025 temperature and precipitation; hidden for Test. |
| Legend/model pills | Partial | Six model definitions are displayed; unavailable forecast models are disabled/not loaded. |

The Checkouts chart draws actuals, q05–q95 bands, q25–q75 bands, median
lines, event bands, a local-time crosshair, and a selected-station highlight.
For display only, it sorts quantiles and clips them to 0–3,200; raw saved
scores are not recomputed from those clipped values.

## 4. Hardcoded text and numbers

The KPI numeric values are **not typed into HTML**. `renderHero()` selects
numeric values from `DATA.targets[target].scores`, which comes from the two
`results_validation_2025.csv` files. The labels “Best deployable model”,
“Versus seasonal naive”, and “ORACLE ceiling (not in service)” are hand-written
template labels.

The “What the validation shows” area does not contain seven prewritten result
bullets. `renderFindings()` constructs up to seven sentences from the score and
pinball-bootstrap data: best deployable model; percentage versus seasonal
naive; forecast-weather versus XGBoost; forecast-weather versus no-weather;
coverage closest to 90%; LSTM versus XGBoost; and Oracle versus best deployable.
Its prose templates and the maximum of seven are hand-written, while model
names, values, confidence intervals, and significance labels come from:

* `reports/interim_evidence/results_validation_2025.csv` and
  `reports/interim_evidence/paired_bootstrap_validation_2025.csv` for Checkouts;
* `reports/returns_evidence/results_validation_2025.csv` and
  `reports/returns_evidence/paired_bootstrap_validation_2025.csv` for Returns.

Other typed text/numbers include the title, tab labels, “How to read” steps,
column headers, model labels, units/legend text, error/locked/unavailable
messages, q05/q25/q50/q75/q95 display labels, the 90% coverage target, the
168-hour featured-week length, and the display clipping range 0–3,200. These
are presentation/configuration constants, not values read from a results file.
The static chart note says “XGBoost has crossing quantiles on many rows”; this
claim is not computed by the dashboard generator. A likely evidence file is
`reports/interim_evidence/prediction_sanity_2025.csv`, but the generator does
not read it.

The footer is typed manually:

> MSML 612 PCS1, Fall 2026, Group 2. 24-hour-ahead hourly forecasts, 50
> stations, 19 quantiles (q05 to q95). Validation results are tuning results,
> not test results. Times are America/New_York.

It is not dynamically sourced, though its 50-station count matches
`station_metadata_mapping.csv`, and the validation/test qualification matches
the page's current inputs.

## 5. Stations

`data/processed/station_metadata_mapping.csv` is the dashboard's selected
station table. It has exactly 50 rows and supplies `station_id`, `lat`, `lon`,
and `capacity` for every row. The generator joins station names from
`data/processed/station_info.csv` by matching selected `station_id` to
`station_info.short_name`; the output station schema is `id`, `name`, `lat`,
`lon`, `cap`.

## 6. Dashboard model roster

| ID | Display name | Color | Flags | Forecast backing file status |
|---|---|---|---|---|
| `seasonal_naive_rolling_8week` | Seasonal naive | `#7D8A8C` | deployable | Checkouts: `seasonal_naive_rolling_8week_validation_2025.parquet`; Returns: missing |
| `xgboost_shared_quantile` | XGBoost | `#D3122A` | deployable | Checkouts: `xgboost_shared_quantile_validation_2025.parquet`; Returns: missing |
| `lstm_quantile` | LSTM | `#E0A800` | deployable, scores only/not loaded | Configured glob has no current matching forecast file |
| `hf_transformer_daily_embed_noweather` | Transformer, no weather | `#007A40` | deployable | Checkouts: `hf_transformer_daily_embed_noweather_validation_2025.parquet`; Returns: missing |
| `hf_transformer_daily_embed_forecast_weather_lead1` | Transformer, forecast weather | `#0A6AA6` | deployable, scores only/not loaded | Configured glob has no current matching forecast file |
| `hf_transformer_daily_embed_observed_weather_oracle` | ORACLE (observed weather) | `#8E3FB5` | `deploy: false`; “Not in service” | Checkouts: `hf_transformer_daily_embed_observed_weather_oracle_validation_2025.parquet`; Returns: missing |

All six use the score and bootstrap CSVs for validation summary rows where a
matching result row exists. “Scores only” means the board can show aggregate
metrics but cannot make that model Focus A or B in the station-week forecast
chart.

## 7. Test-set status

The locked 2026 test has **not** been incorporated into this dashboard build:
the generated artifact's `DATA.test.checkouts` and `DATA.test.returns` are
empty, and the Test tab uses its locked placeholder. No current dashboard
input is a 2026 demand-label file. `build_dashboard.py` does not reference
`data/processed/locked_test_2026/`.

If someone explicitly supplies `--test-dir`, the generator will read
`results_test_2026_*.csv` aggregate score files (not row-level label files) and
temporarily writes then deletes `_combined_test.csv` in that supplied directory.
That optional mode was not run in this audit. Separately, the normal generator
reads the whole `weather_hourly.parquet` before selecting 2025 featured weeks;
this is weather context, not demand labels, and its date range was not inspected
to avoid touching any 2026 material.

## 8. Git and test-suite record

Current branch: `dhanraj/final-test`.

Current `git status --short` at audit time:

```text
 M slurm/repro_validation.sh
 M src/check_reproduction.py
?? dashboard/
?? reports/interim_evidence/seed_check/invalid_5epoch_run_loss.csv
```

The project test command recorded in the repository logs is:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

The latest completed log located in this audit was
`logs/pytest_event_extension.log`, reporting `13 passed in 8.01s`. A later
`logs/pytest_tasks1_2.log` has no final pass/fail summary (it ends during
`tests\test_transformer_model.py`), so it is not evidence of a completed pass.
No test command was run for this audit.

## Broken, inconsistent, or suspicious items

* The headline says the page supports Checkouts and Returns, but the current
  build has no Returns row-level predictions; its chart/map comparison is
  therefore unavailable despite valid Returns score rows.
* LSTM and forecast-weather transformer are shown in the roster/scoreboard but
  have no matched row-level prediction file, so they are scores-only.
* The Test 2026 control is visible although it is intentionally locked and has
  no loaded test scores.
* `weather_hourly.parquet` is read without a pre-read 2025 date filter; the
  subsequent featured-week selection is 2025-only, but avoiding any physical
  read of later weather rows would require filtering at storage/read level.
* The generator's optional `--test-dir` path creates and deletes a temporary
  `_combined_test.csv`, which is a write side effect inappropriate for a
  strictly read-only audit/test-data workflow.
* The static statement about XGBoost quantile crossings is not tied to a
  dashboard input or an on-page calculation.
