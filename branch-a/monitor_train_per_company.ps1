# ==============================================================
#  monitor_train_per_company.ps1
#  Check status of per-company training run anytime.
# ==============================================================
$ErrorActionPreference = 'SilentlyContinue'
$root    = Split-Path -Parent $MyInvocation.MyCommand.Path
$logDir  = Join-Path $root "logs"
$logFile = Join-Path $logDir "training_per_company.log"
$pidFile = Join-Path $logDir "training_per_company.pid"
$linuxPid = (& wsl -d Ubuntu-24.04 -- wslpath -a $pidFile 2>$null).Trim()

Write-Host ""
Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor DarkGray
Write-Host "  Branch A | PER-COMPANY | Training Monitor" -ForegroundColor White
Write-Host "  $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" -ForegroundColor DarkGray
Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor DarkGray

# ── Process status ────────────────────────────────────────────
$isRunning = (& wsl -d Ubuntu-24.04 -- bash -c @"
if [ -f '$linuxPid' ]; then
  PID=`$(cat '$linuxPid')
  if kill -0 "`$PID" 2>/dev/null; then echo "yes:`$PID"; else echo "no"; fi
else echo "no"; fi
"@).Trim()

Write-Host ""
if ($isRunning -like "yes:*") {
    $pid = $isRunning.Split(":")[1]
    Write-Host "  🟢 Training is RUNNING  (PID: $pid)" -ForegroundColor Green
} else {
    Write-Host "  🔴 Training is NOT running" -ForegroundColor Red
    Write-Host "     Start with: .\start_train_per_company.ps1" -ForegroundColor Yellow
}

# ── GPU status ────────────────────────────────────────────────
Write-Host ""
Write-Host "  🎮 RTX 4090 Status:" -ForegroundColor Cyan
$gpu = (& wsl -d Ubuntu-24.04 -- nvidia-smi --query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw --format=csv,noheader,nounits 2>$null).Trim()
if ($gpu) {
    $p = $gpu -split ","
    Write-Host ("     {0} | Temp: {1}°C | GPU: {2}% | VRAM: {3}/{4} MiB | Power: {5}W" -f $p[0].Trim(),$p[1].Trim(),$p[2].Trim(),$p[3].Trim(),$p[4].Trim(),$p[5].Trim()) -ForegroundColor White
}

# ── Model count summary ───────────────────────────────────────
Write-Host ""
Write-Host "  📊 Per-Company Model Summary:" -ForegroundColor Cyan

$modelDir = Join-Path $root "artifacts\models\per_company"
if (Test-Path $modelDir) {
    $timeframes = @('3m','5m','15m','45m','1h','1d')

    $allProgress = Get-ChildItem $modelDir -Filter "*.progress.json" -ErrorAction SilentlyContinue
    $total       = $allProgress.Count
    $complete    = ($allProgress | Where-Object {
        $d = Get-Content $_.FullName | ConvertFrom-Json
        $d.status -eq 'complete'
    }).Count
    $running     = ($allProgress | Where-Object {
        $d = Get-Content $_.FullName | ConvertFrom-Json
        $d.status -eq 'running'
    }).Count

    $kerasCount  = (Get-ChildItem $modelDir -Filter "*.keras" -Exclude "*.checkpoint.keras" -ErrorAction SilentlyContinue).Count

    Write-Host ("     Total progress files : {0,5}" -f $total) -ForegroundColor DarkGray
    Write-Host ("     ✅ Complete models   : {0,5}" -f $complete) -ForegroundColor Green
    Write-Host ("     ⏳ In-progress       : {0,5}" -f $running) -ForegroundColor Yellow
    Write-Host ("     💾 .keras files saved: {0,5}" -f $kerasCount) -ForegroundColor Cyan

    # Per-timeframe breakdown
    Write-Host ""
    Write-Host "     Breakdown by timeframe:" -ForegroundColor DarkGray
    foreach ($tf in $timeframes) {
        $tfDone = ($allProgress | Where-Object { $_.Name -like "*_$tf.progress.json" } | Where-Object {
            $d = Get-Content $_.FullName | ConvertFrom-Json
            $d.status -eq 'complete'
        }).Count
        $tfTotal = ($allProgress | Where-Object { $_.Name -like "*_$tf.progress.json" }).Count
        $bar = if ($tfTotal -gt 0) { "█" * [math]::Floor($tfDone / [math]::Max($tfTotal,1) * 20) + "░" * (20 - [math]::Floor($tfDone / [math]::Max($tfTotal,1) * 20)) } else { "░" * 20 }
        Write-Host ("       {0,-5} [{1}] {2}/{3}" -f $tf, $bar, $tfDone, $tfTotal) -ForegroundColor DarkGray
    }

    # Show last 5 completed
    Write-Host ""
    Write-Host "     Last 5 completed models:" -ForegroundColor DarkGray
    Get-ChildItem $modelDir -Filter "*.keras" -Exclude "*.checkpoint.keras" -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending |
        Select-Object -First 5 |
        ForEach-Object { Write-Host ("       ✅ {0}" -f $_.Name) -ForegroundColor Green }
} else {
    Write-Host "     No models yet — training hasn't started." -ForegroundColor DarkGray
}

# ── Log tail ─────────────────────────────────────────────────
Write-Host ""
Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor DarkGray
Write-Host "  📝 Last 30 lines of log:" -ForegroundColor Cyan
Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor DarkGray

if (Test-Path $logFile) {
    Get-Content $logFile -Tail 30 | ForEach-Object {
        if     ($_ -like "*ERROR*" -or $_ -like "*WARNING*") { Write-Host "  $_" -ForegroundColor Red }
        elseif ($_ -like "*ALL DONE*" -or $_ -like "*DONE*") { Write-Host "  $_" -ForegroundColor Green }
        elseif ($_ -like "*══*" -or $_ -like "*START*")      { Write-Host "  $_" -ForegroundColor Cyan }
        elseif ($_ -like "*SKIP*")                            { Write-Host "  $_" -ForegroundColor DarkGreen }
        elseif ($_ -like "*TRAIN*")                           { Write-Host "  $_" -ForegroundColor Yellow }
        else                                                  { Write-Host "  $_" -ForegroundColor DarkGray }
    }
} else {
    Write-Host "  (no log yet)" -ForegroundColor DarkGray
}

Write-Host ""
Write-Host "  Full log : $logFile" -ForegroundColor DarkGray
Write-Host "  Stop     : .\stop_train_per_company.ps1" -ForegroundColor DarkGray
Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor DarkGray
Write-Host ""
