# Probabilistic Station-Level Demand Forecasting for Capital Bikeshare

**Course:** MSML 612 PCS1 (Deep Learning), Fall 2026 | **Group 2:** Dylan Boone, Dhanraj Nandurkar
**Repository:** https://github.com/dan0003umd/bikeshare-forecasting | **Last updated:** Dec 10, 2026 | **Status: final submission**

**Final report:** submitted on Canvas, Dec 11, 2026. The 2026 test results were produced from commit `37b8517c9ddb43490baa301214366ee747c2445a`; tag `v1.0-final` marks the merge of the final submission branch.
Reports in `reports/` other than `reports/test_2026_run/` are interim-era snapshots (they show pre-refit XGBoost numbers, for example pinball 0.5644). The final numbers are in the table below and in the final report.

## 1. What this project does

Capital Bikeshare staff move bikes between stations by truck, but those moves are not recorded, so the number
of bikes at a station reflects hidden rebalancing. We therefore forecast **demand** (check-outs and returns per
station per hour), which the trip history records directly.

We build a transformer that forecasts the **full probability distribution** of hourly demand at each station
over the next 24 hours, using trip history, weather and calendar data. The output is a Negative Binomial
distribution (a standard choice for count data), from which quantiles are derived. Like a weather forecast
giving the chance of rain, the model gives the probability that demand exceeds a threshold.

Main questions
1. Does a transformer beat standard baselines on probabilistic accuracy?
2. Does one model trained across many stations (with learned station embeddings) beat independent per-station models?
3. How much do weather forecasts help? (no weather vs. observed vs. 1-day-ahead forecast weather)
4. How do forecasts behave on event days (Nationals home games, Cherry Blossom Festival)?

Known limitation: observed check-outs understate true demand when a station is empty (censoring). We evaluate
high-capacity stations that rarely run empty separately to gauge this effect.

## 2. Project status and final results

All project work is complete. The 2026 test window was scored once, from commit `37b8517c9ddb43490baa301214366ee747c2445a` (the origin-safe XGBoost refit), and not rerun.

Test results, Jan-Sep 2026 (50 stations x 272 days x 24 h = 326,400 rows per target). Mean pinball loss over 19 quantiles (lower is better):

| Model | Checkouts | Returns |
|---|---|---|
| Transformer, observed weather (OR; ceiling, not deployable) | 0.5810 | 0.5587 |
| **Transformer, day-ahead forecast weather (FW; deployable)** | **0.5893** | **0.5686** |
| Transformer, no weather (NW) | 0.6001 | 0.5885 |
| LSTM | 0.6230 | 0.6052 |
| XGBoost (origin-safe) | 0.6312 | 0.6148 |
| Seasonal naive | 0.6771 | 0.6608 |

FW is 13.0% (checkouts) and 14.0% (returns) below seasonal naive. Validation (2025) gives the same ranking.

| Area | Status |
|---|---|
| Data pipeline (trips, station info, weather, calendar, events) | [x] done |
| Metrics (pinball, CRPS from the quantile grid, coverage, MAE) | [x] one shared implementation |
| Baselines (seasonal naive, XGBoost, LSTM) and transformer variants | [x] done |
| XGBoost forecast-origin leak found and fixed | [x] see report, Section 4 |
| One-shot 2026 test | [x] done, not rerun |
| Dashboard | [x] `dashboard/` (see `dashboard/README.md`) |
| Final report | [x] submitted |

## 3. Data sources

| Data | Source | Used for |
|---|---|---|
| Trip history | Monthly zips: `https://s3.amazonaws.com/capitalbikeshare-data/YYYYMM-capitalbikeshare-tripdata.zip` (overview: https://capitalbikeshare.com/system-data) | Check-outs and returns per station per hour |
| Station info | GBFS feed: `https://gbfs.lyft.com/gbfs/1.1/dca-cabi/en/station_information.json` | Names, coordinates, dock capacity |
| Observed weather | Open-Meteo Historical Weather API (https://open-meteo.com/en/docs/historical-weather-api) | Hourly temperature, precipitation, wind for DC |
| Forecast weather | Open-Meteo Previous Runs API (https://open-meteo.com/en/docs/previous-runs-api) | Forecast as issued one day ahead |
| Holidays | Python `holidays` package | Holiday flags |
| Events | Hand-built CSV | Nationals home games, Cherry Blossom Festival |

Use the Previous Runs API, not the Historical Forecast API, for forecast weather. The latter stitches together
the first hours of each model run, so it tracks actual conditions too closely to count as a real forecast.
Check early with one test call that the Previous Runs API really covers January 2023 onward.

The public data page still lists an older column layout. Current trip files are reported to use `ride_id`,
`rideable_type`, `started_at`, `ended_at`, start and end station name and id, coordinates and `member_casual`.
`build_hourly.py` checks the needed columns and stops with a clear message listing the real columns if one is missing.

## 4. How the data is processed

`python -m src.build_hourly` turns the monthly trip files into one table: **one row per selected station per hour**.

1. Each monthly file is read separately (the laptop only has 8 GB of RAM) and reduced to hourly counts.
2. Check-outs are counted from the start station and start time. Returns are counted from the end station and
   end time. A trip with only one known station still counts on that side.
3. Trips with an unreadable timestamp are dropped. Repeated rows are removed, including a trip that appears in
   two neighbouring monthly files (only trips near a month boundary can do this).
4. Trip times in the files are local (Eastern) wall-clock time. They are converted to **UTC**. The one repeated
   hour each November is ambiguous: its trips go to the first occurrence, and both physical hours get
   `dst_overlap = True` so they can be masked in evaluation.
5. Stations are chosen from those active at the start and at the end of the period, ranked by check-outs
   **before 2025-01-01** (training years only), keeping the top `N_STATIONS` (default 50). Zero-filling therefore
   never invents demand for a closed or not-yet-opened station.
6. Every selected station is given a row for every hour (zero where there were no trips).

Output files in `data/processed/` (not committed to git):

| File | Contents |
|---|---|
| `station_hourly.parquet` | `station_id, ts_utc, checkouts, returns, net_outflow, dst_overlap` |
| `station_summary.csv` | Selected stations with totals and the longest idle run (hours) |
| `build_report.json` | Counts of rows read, duplicates, bad timestamps, trips without a station, window dates |

Planned next: attach weather (joined on UTC timestamp only; observed and forecast in separate columns),
calendar flags (hour, weekday and month from local time; holidays and events joined on date), and station
capacity and coordinates (joined on station id; check which GBFS field matches the trip files' station ids).

## 5. Experiment design

- **Split (chronological):** train 2023-2024, validation 2025, locked test Jan-Sep 2026, scored once. Forecast origin is local midnight (America/New_York); DST-change days are excluded.
- **Task:** forecast the next 24 hours of hourly check-outs and returns, from several forecast start times.
- **Metrics:** pinball (quantile) loss, CRPS, interval coverage (for example, do 90% intervals contain the true
  value about 90% of the time), and MAE of the median forecast. All models are scored by the same code on the
  same windows.
- **Baselines:** seasonal naive, per-station Negative Binomial, XGBoost, LSTM; Chronos-2 (`amazon/chronos-2`,
  zero-shot) as the foundation-model reference.
- **Transformer:** Hugging Face `TimeSeriesTransformerForPrediction` with a Negative Binomial output and
  learned station embeddings, trained as a single model across all selected stations; compared with and
  without the embeddings.

## 5b. Cluster scripts

`slurm/final_test.sh`, `slurm/refit_xgboost.sh` and `slurm/repro_validation.sh` were run on the UMD Zaratan cluster. They contain Zaratan-specific absolute paths (`/scratch/zt1/project/msml612/...`) that you must change to your own before running them elsewhere. Training can also be run locally with `python -m src.train_transformer` and `python -m src.train_lstm`, but the reported numbers came from the cluster runs.

## 6. Reproducibility guide

**Tested setup:** Windows 10/11, Python 3.11.9, numpy 2.4.6, pandas 3.1.0, pyarrow 26.0.0, scikit-learn 1.9.1,
statsmodels 0.15.0, xgboost 3.2.0, transformers 5.20.2, torch 2.14.1+cu130, NVIDIA GTX 1650 (4 GB), 8 GB RAM.
macOS and Linux should work for the data steps; use the matching PyTorch command from pytorch.org.

**Step 1: get the code**

    git clone https://github.com/dan0003umd/bikeshare-forecasting.git
    cd bikeshare-forecasting

**Step 2: create the environment** (PowerShell; on macOS/Linux use `python3 -m venv .venv` and `source .venv/bin/activate`)

    py -3.11 -m venv .venv
    .\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
    python -m pip install --upgrade pip

**Step 3: install PyTorch first**, using the command from https://pytorch.org/get-started/locally/ for your
system. With an NVIDIA GPU, run `nvidia-smi`, read "CUDA Version", and pick a build that is not newer than it.
On the tested laptop (CUDA 13.1 driver) this was:

    pip install torch --index-url https://download.pytorch.org/whl/cu130

**Step 4: install the other packages and check**

    pip install -r requirements.txt
    python -m src.check_env               # versions; "cuda ready: True" if a GPU is available
    python -m pytest -q                   # all tests should pass (pytest is in requirements.txt)

**Step 5: download the data**

    python -m src.download_trips          # monthly zips -> data/raw/trips (re-run to resume; 404 = not published yet)
    python -m src.download_station_info   # -> data/processed/station_info.csv

To pin a fixed end month so results can be repeated exactly, use `python -m src.download_trips --end YYYYMM`.

**Step 6: build the hourly table**

    python -m src.build_hourly            # or: python -m src.build_hourly --stations 100

**Step 7: sanity-check the result.** Open `data/processed/build_report.json` and confirm the months listed,
the number of stations selected, and the dropped-row counts. Keep this file with any results you report.

Reproducibility rules for everything we add
- Fixed random seed (42) in every training or sampling script, and record library versions with results.
- Settings live in `src/config.py` (start month, station count, selection date). Do not hard-code them elsewhere.
- Every reported number comes from a script in `src/`, not from a manual notebook edit.
- The set of monthly files used is recorded in `build_report.json`; a later download of newer months changes the window.
- The 2026 test window was scored once (commit 37b8517). Do not rerun it or tune on it.

## 7. Repository layout

    src/                 data download and hourly table builders, weather and calendar features, metrics,
                         baselines (seasonal naive, XGBoost), LSTM, transformer, training scripts, config
    tests/               unit tests (pytest)
    slurm/               Zaratan job scripts for the refit, validation repro and the one-shot test
    dashboard/           final dashboard (index.html, build_dashboard.py, template.html)
    reports/             evidence packages; reports/test_2026_run/ holds the final test run
    data/                raw and processed data (ignored by git)
    CONTRIBUTIONS.md     who did what

## 8. Working together

- Run `git pull --rebase` before you start, commit small and often, and push when a step works.
- Do not commit data, model files or `.venv` (the `.gitignore` blocks them). Share the processed Parquet file
  through the shared Drive folder.
- Add a line to `CONTRIBUTIONS.md` when you finish something; the reports need an individual-contributions section.
- Keep the status table in section 2 current.

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| PowerShell says scripts are disabled | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again |
| `py -3.12` says no suitable runtime | Use the version `py -0` lists, for example `py -3.11` |
| `cuda ready: False` | The CPU build of PyTorch is installed. Uninstall it and reinstall with a CUDA command |
| Download shows 404 for a month | Not published yet, or the file name changed; check the bucket index page |
| `build_hourly` stops: "missing columns" | The message lists the real columns; update `REQUIRED` in `src/build_hourly.py` |
| Out of memory | Close browsers; use fewer stations with `--stations 50` |
| Station ids do not match the GBFS feed | Compare `station_info.csv` columns (`short_name` vs `station_id`) with the trip files |

## 11. References (full list is in the final report)

1. Cheng, J., de Almeida Correia, G.H., Cats, O. and Azadeh, S.S., 2026. T-STAR: A context-aware transformer
   framework for short-term probabilistic demand forecasting in dock-based shared micro-mobility.
   Transportation Research Part C: Emerging Technologies, 192, p.105899.
2. Capital Bikeshare System Data (capitalbikeshare.com/system-data).
3. Open-Meteo Historical Weather and Previous Runs APIs (open-meteo.com).
4. Ansari, A.F., et al., 2025. Chronos-2: From univariate to universal forecasting. arXiv:2510.15821.
5. Hugging Face Transformers documentation, Time Series Transformer.
