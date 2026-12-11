# Forecast Board

On Zaratan, run `python dashboard/build_dashboard.py --predictions-dir data/predictions --returns-predictions-dir data/predictions/returns --out dashboard/index.html`.
Open `dashboard/index.html` directly in a browser; it has no network dependencies.
Edit `MODEL_FILES` near the top of `dashboard/build_dashboard.py` when a prediction artifact uses a different filename.
Use `--dry-run` to see found and missing target/model prediction combinations without writing HTML.
Pass `--test-dir PATH` only after the locked test is run; files named `results_test_2026_<model>.csv` are then added to the Test 2026 scoreboard.
The generator reads validation score/bootstrap CSVs at build time and keeps unavailable models visibly marked as not loaded.
