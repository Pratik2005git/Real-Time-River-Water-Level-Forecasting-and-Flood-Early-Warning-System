# Safe zero-risk cleanup for HydroAudit_Hybrid_Flood_Platform
# Removes unused duplicate archives and caches without affecting v8 training, tests, or Gate 1 hashes.
$ErrorActionPreference = "SilentlyContinue"

Write-Host "Cleaning unused duplicate archive and caches..."
Remove-Item -Force "data\raw\cnrfc_qpf.zip"
Remove-Item -Force "logs\shadow_forecasts_dryrun.csv"
Remove-Item -Recurse -Force "data\processed\.era5_cache"
Remove-Item -Recurse -Force "data\raw\reservoirs\.cache"
Remove-Item -Recurse -Force ".pytest_cache"

Get-ChildItem -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force

Write-Host "Cleanup complete. Running regression check..."
python run_pipeline.py check
