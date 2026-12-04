#!/usr/bin/env python3
"""
Master Orchestrator for HydroAudit-Hybrid v8 IEEE Conference Paper Results.

Runs all 4 non-destructive result-generation modules in sequence from the repo root:
  01_dataset_and_stat_tests.py          -> Table I + HAC DM tests + paired bootstrap 95% CIs
  02_flood_slice_cvpd_uq_sensitivity.py -> Flood-slice NSE/KGE + CVPD/FPVD + UQ & gamma/bin sensitivity
  03_dl_baselines_shap_shadow.py        -> 1-layer LSTM & 1D-CNN (or MLP fallback) + SHAP + shadow stats
  04_generate_ieee_figures.py           -> 6 vector PDF/PNG figures (300 DPI) + unified LaTeX tables

Finally packages `reports/ieee_conference/ieee_results_upload_bundle.zip` containing all JSONs,
CSVs, LaTeX tables, and PDF/PNG figures so you can upload one single ZIP to generate the full
6-8 page IEEEtran conference paper with zero manual transcription errors.

Usage (from repo root C:\\Users\\Kajal\\Downloads\\files\\HydroAudit_Hybrid_Flood_Platform):
  python tools\\ieee_conference\\run_all_ieee_results.py
  python tools\\ieee_conference\\run_all_ieee_results.py --dl-horizons 6 12 24
  python tools\\ieee_conference\\run_all_ieee_results.py --skip-dl
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_mod(filename: str):
    path = HERE / filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def package_bundle(out_dir: Path) -> Path:
    bundle = out_dir / "ieee_results_upload_bundle.zip"
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out_dir.rglob("*")):
            if p.is_file() and p.name != bundle.name:
                zf.write(p, arcname=p.relative_to(out_dir))
    return bundle


def main():
    ap = argparse.ArgumentParser(description="Generate all HydroAudit-Hybrid v8 IEEE Conference results.")
    ap.add_argument("--dl-horizons", nargs="+", type=int, default=[6, 12, 24], help="Horizons for DL baselines")
    ap.add_argument("--skip-dl", action="store_true", help="Skip DL baseline training (faster dry-run)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    print("=" * 72)
    print("HydroAudit-Hybrid v8 — IEEE Conference Result Generation Pipeline")
    print(f"Repo root: {REPO_ROOT}")
    print("=" * 72)

    m1 = _load_mod("01_dataset_and_stat_tests.py")
    m1.main()

    m2 = _load_mod("02_flood_slice_cvpd_uq_sensitivity.py")
    m2.main()

    m3 = _load_mod("03_dl_baselines_shap_shadow.py")
    m3.main(horizons=args.dl_horizons, skip_dl=args.skip_dl)

    m4 = _load_mod("04_generate_ieee_figures.py")
    m4.main()

    out_dir = REPO_ROOT / "reports" / "ieee_conference"
    bundle = package_bundle(out_dir)

    elapsed = time.perf_counter() - t0
    print("=" * 72)
    print(f"ALL IEEE CONFERENCE RESULTS COMPLETE in {elapsed:.1f}s")
    print(f"Outputs folder : {out_dir}")
    print(f"Upload bundle  : {bundle}")
    print("=" * 72)


if __name__ == "__main__":
    main()
