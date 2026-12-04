# HydroAudit-Hybrid v8 — IEEE Conference Result-Generation Scripts

Non-destructive script pack for generating all empirical tables, statistical tests, deep learning baselines, early-warning metrics (CVPD/FPVD), uncertainty sensitivity sweeps, SHAP interpretability, and 300 DPI vector IEEE figures directly from your `HydroAudit_Hybrid_Flood_Platform` repository.

## Quick Start (Windows PowerShell)

1. Extract this ZIP directly into your repo root (`C:\Users\Kajal\Downloads\files\HydroAudit_Hybrid_Flood_Platform`) so the scripts live under `tools\ieee_conference\`.
2. Optional (for PyTorch LSTM/1D-CNN and TreeSHAP; scripts fall back gracefully if omitted):
   ```powershell
   pip install torch shap
   ```
3. Run the full suite from the repo root:
   ```powershell
   cd C:\Users\Kajal\Downloads\files\HydroAudit_Hybrid_Flood_Platform
   python tools\ieee_conference\run_all_ieee_results.py
   ```
4. Upload `reports\ieee_conference\ieee_results_upload_bundle.zip` back to chat to compile the complete 6–8 page `IEEEtran` conference paper with zero manual transcription errors.

## Included Modules
- `01_dataset_and_stat_tests.py`: Table I dataset & split summary (`RIOC1` 31/34 ft + 29 ft flood slice), HAC Diebold-Mariano tests, and 500-resample paired block-bootstrap 95% CIs across standalone models and the 1,015-cycle CNRFC `RIOC1` blend.
- `02_flood_slice_cvpd_uq_sensitivity.py`: Full vs. flood-slice RMSE/MAE/NSE/KGE, Albared et al. (2024) CVPD & FPVD lead times, PICP/PINAW/Winkler scores, and 3-point sensitivity sweeps on CQR `gamma` (`0.010 / 0.025 / 0.050`) and Mondrian stage bins.
- `03_dl_baselines_shap_shadow.py`: Compact 1-layer LSTM (Le et al., 2021) and 1D-CNN (Albared et al., 2024) on the exact zero-leakage split (with automatic scikit-learn neural fallback if PyTorch is absent), global TreeSHAP (or permutation fallback) for `+6h/+12h/+24h`, live `logs/shadow_forecasts.csv` telemetry, and negative ablation digest.
- `04_generate_ieee_figures.py`: Generates 6 publication-grade 300 DPI vector PDF (+ PNG) figures sized to `IEEEtran` column widths (`3.50 in` / `7.16 in`) plus `tables/all_ieee_tables.tex`.
- `run_all_ieee_results.py`: Runs all 4 modules in order and packages `reports\ieee_conference\ieee_results_upload_bundle.zip`.
