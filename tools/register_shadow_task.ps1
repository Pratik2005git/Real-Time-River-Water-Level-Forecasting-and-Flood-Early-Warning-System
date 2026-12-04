# Registers an hourly Windows Task Scheduler job for HydroAudit-Hybrid live shadow-mode logging.
# Run from the repository root in PowerShell:
#   powershell -ExecutionPolicy Bypass -File tools/register_shadow_task.ps1
# To remove later:
#   Unregister-ScheduledTask -TaskName "HydroAuditShadowHourly" -Confirm:$false

$RepoDir = (Get-Location).Path
$PythonExe = (Get-Command python).Source
$Action = New-ScheduledTaskAction -Execute $PythonExe -Argument "tools/live_shadow_runner.py --once" -WorkingDirectory $RepoDir
$Trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Hours 1) -RepetitionDuration (New-TimeSpan -Days 365)
$Settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable
Register-ScheduledTask -TaskName "HydroAuditShadowHourly" -Action $Action -Trigger $Trigger -Settings $Settings -Description "Hourly live shadow-mode Russian River flood forecast logging for HydroAudit-Hybrid" -Force
Write-Host "Registered hourly task 'HydroAuditShadowHourly' -> $RepoDir\logs\shadow_forecasts.csv"
