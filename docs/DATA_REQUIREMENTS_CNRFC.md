# Data from CNRFC (official NWS forecasts) - items 1 and 2

Source: NWS California-Nevada River Forecast Center (CNRFC). Both datasets are free and need no account.
Archive page: https://www.cnrfc.noaa.gov/arc_search.php   (Research / Outreach > Data Archive)

**Script:** `tools/cnrfc_downloader.py` (standard library only) downloads and verifies both datasets.

## A. Official deterministic forecasts (for the head-to-head comparison) — COMPLETED
* **Archive downloaded & verified**: 1,015 `*_RussianNapa_csv_export.zip` cycles covering the full test period `2024-10-01 12Z` .. `2026-11-07 12Z`.
* **Critical station-ID finding**: USGS 11467000 ("Russian River near Guerneville", located at Hacienda Bridge) corresponds to CNRFC **`RIOC1`** (Action: `31.0 ft`, Minor Flood: `34.0 ft`), **not** `GUEC1` (downstream in downtown Guerneville, Action `29` / Flood `32` / Mod `35` / Maj `40 ft`). Across 18,528 overlapping observed hours, CNRFC `RIOC1` `QINE` matches USGS 11467000 discharge with **r = 0.99946** (median relative difference `-0.09%`), whereas `GUEC1` peaks 22–28% higher. This resolves the previously unexplained Nov 2024 crest difference (`34.65 ft` at Guerneville vs. `37.26–37.32 ft` at USGS 11467000).
* **CSV column format**: In `RussianNapa_csv_export.csv`, both `RIOC1` and `GUEC1` are exported as discharge `QINE` (kcfs), not stage `SSTG`. `src/early_warning/nws_comparison.py` (`python run_pipeline.py nws`) verifies observed flow consistency and maps `RIOC1` `QINE` to stage via an empirical USGS 11467000 rating curve, writing `reports/nws_comparison_report.json`.
* To re-run locally: unzip `cnrfc_deterministic.zip` into `data/raw/cnrfc_deterministic/` and run `python run_pipeline.py nws`.

## B. Official precipitation forecasts (QPF) - for item 2 (rain forecasts to improve +12h..+24h) — PENDING
Same archive page, "Select Archived Product":
* **RNOHD0RSA** - CNRFC Days 1-3 Basin 6-Hour QPF and Freezing Levels  [from 10/2012]
* **RNOHD2RSA** - CNRFC Days 4-6 Basin 6-Hour QPF and Freezing Levels  [from 10/2012]
* Dates: storm windows (`2024-11-19..24`, `2025-02-01..07`, `2026-01-03..07`) or full test period.
* Save as `data/raw/cnrfc_qpf/<original file name>`.

Why this and not raw weather-model grids (HRRR/GFS): CNRFC QPF is the exact basin-averaged rainfall forecast the NWS river model uses, and the completed head-to-head benchmark (`reports/nws_comparison_report.json`) confirms that CNRFC beats our model at +12h (>=15 ft) and +24h primarily because it incorporates QPF.

## What the oracle experiment says about the value (`reports/forecast_rain_oracle_experiment.json`)
Feeding the existing correction model a synthetic forecast built from observed radar rain on 49 storm days:
| forecast quality | +6h | +12h | +24h |   (change in RMSE vs no-rain correction, leave-one-storm-out)
|---|---|---|---|
| perfect | -9% | -24% | -23% |
| log-normal error sigma 0.5 | -7% | -21% | -33% |
| sigma 1.0 | -5% | -12% | -25% |
Real forecasts have timing and placement errors, so expect less than the middle row. It is an upper-bound estimate, not a result.
