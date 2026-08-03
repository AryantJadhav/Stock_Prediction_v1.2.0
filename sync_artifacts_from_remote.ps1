# ==============================================================
#  sync_artifacts_from_remote.ps1
#
#  Resumable, smart downloader that pulls models & artifacts
#  from your remote RTX 4090 system to this local machine.
#
#  Features:
#    - Resumable: If stopped/canceled, it resumes exactly where left off.
#    - Smart Skip: Checks file size & timestamps; skips already downloaded files.
#    - Watch Mode: Use -Watch to continuously sync as new models complete.
# ==============================================================
[CmdletBinding()]
param(
    [string]$RemoteHost = "100.78.76.96",
    [string]$RemoteUser = "aryant",
    [string]$RemotePath = "/home/aryant/Stock_Prediction_v1.2.0/branch-a/artifacts",
    [switch]$Watch,
    [int]$IntervalSeconds = 60
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$localTarget = Join-Path $root "branch-a\artifacts"

# Ensure local artifacts directory exists
New-Item -ItemType Directory -Force -Path $localTarget | Out-Null

$winRoot = (& wsl -d Ubuntu-24.04 -- wslpath -a $localTarget).Trim()

function Sync-Artifacts {
    Write-Host ""
    Write-Host "[$(Get-Date -Format 'HH:mm:ss')] Syncing artifacts from $RemoteUser@$RemoteHost..." -ForegroundColor Cyan

    # rsync flags:
    # -a (archive mode)
    # -v (verbose)
    # -z (compress stream)
    # -P (--partial --progress: keep partial transfers and show progress)
    # --update (skip files that are newer on receiver)
    # --inplace (update destination files directly)
    & wsl -d Ubuntu-24.04 -- rsync -avzP --update --inplace "$RemoteUser@${RemoteHost}:$RemotePath/" "$winRoot/"

    if ($LASTEXITCODE -eq 0) {
        Write-Host "[$(Get-Date -Format 'HH:mm:ss')] Sync complete!" -ForegroundColor Green
    } else {
        Write-Host "[$(Get-Date -Format 'HH:mm:ss')] Sync interrupted or encountered an error. Safe to re-run anytime." -ForegroundColor Yellow
    }
}

if ($Watch) {
    Write-Host "===================================================" -ForegroundColor DarkGray
    Write-Host "  Continuous Watch Mode Enabled (Interval: ${IntervalSeconds}s)" -ForegroundColor White
    Write-Host "  Press Ctrl+C anytime to stop." -ForegroundColor DarkGray
    Write-Host "===================================================" -ForegroundColor DarkGray
    while ($true) {
        Sync-Artifacts
        Start-Sleep -Seconds $IntervalSeconds
    }
} else {
    Sync-Artifacts
}
