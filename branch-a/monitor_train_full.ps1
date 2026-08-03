# ==============================================================
#  monitor_train_full.ps1
#  Check status of the full-database training run anytime.
#  Shows: process status, GPU info, per-model progress, log tail.
# ==============================================================
$ErrorActionPreference = 'SilentlyContinue'
$root    = Split-Path -Parent $MyInvocation.MyCommand.Path
$logDir  = Join-Path $root "logs"
$logFile = Join-Path $logDir "training_full.log"
$pidFile = Join-Path $logDir "training_full.pid"

$linuxLog = (& wsl -d Ubuntu-24.04 -- wslpath -a $logFile 2>$null).Trim()
$linuxPid = (& wsl -d Ubuntu-24.04 -- wslpath -a $pidFile 2>$null).Trim()

Write-Host ""
Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor DarkGray
Write-Host "  Branch A | FULL DATABASE | Training Monitor" -ForegroundColor White
Write-Host "  $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" -ForegroundColor DarkGray
Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor DarkGray

# ── Process status ────────────────────────────────────────────
$isRunning = (& wsl -d Ubuntu-24.04 -- bash -c @"
if [ -f '$linuxPid' ]; then
  PID=`$(cat '$linuxPid')
  if kill -0 "`$PID" 2>/dev/null; then echo "yes:`$PID"; else echo "no"; fi
else
  echo "no"
fi
"@).Trim()

Write-Host ""
if ($isRunning -like "yes:*") {
    $pid = $isRunning.Split(":")[1]
    Write-Host "  🟢 Training is RUNNING   (PID: $pid)" -ForegroundColor Green
} else {
    Write-Host "  🔴 Training is NOT running" -ForegroundColor Red
    Write-Host "     Start with: .\start_train_full.ps1" -ForegroundColor Yellow
}

# ── GPU status ────────────────────────────────────────────────
Write-Host ""
Write-Host "  🎮 RTX 4090 Status:" -ForegroundColor Cyan
$gpu = (& wsl -d Ubuntu-24.04 -- nvidia-smi --query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw --format=csv,noheader,nounits 2>$null).Trim()
if ($gpu) {
    $p = $gpu -split ","
    Write-Host ("     {0} | {1}°C | GPU: {2}% | VRAM: {3}/{4} MiB | Power: {5}W" -f $p[0].Trim(),$p[1].Trim(),$p[2].Trim(),$p[3].Trim(),$p[4].Trim(),$p[5].Trim()) -ForegroundColor White
} else {
    Write-Host "     (nvidia-smi unavailable in WSL)" -ForegroundColor DarkGray
}

# ── Model progress ────────────────────────────────────────────
Write-Host ""
Write-Host "  📊 Model Status (full dataset — all_<timeframe>):" -ForegroundColor Cyan

$timeframes  = @('3m','5m','15m','45m','1h','1d')
$modelDir    = Join-Path $root "artifacts\models"
$allComplete = $true
$totalDone   = 0

foreach ($tf in $timeframes) {
    $modelName    = "contextual_branch_a_all_$tf"
    $progressFile = Join-Path $modelDir "$modelName.progress.json"
    $kerasFile    = Join-Path $modelDir "$modelName.keras"

    if (Test-Path $progressFile) {
        $data    = Get-Content $progressFile | ConvertFrom-Json
        $epochs  = [int]$data.completed_epochs
        $status  = $data.status
        $hasFile = Test-Path $kerasFile

        if ($status -eq 'complete' -and $hasFile) {
            $acc = if ($data.test_metrics -and $data.test_metrics.accuracy) {
                " | Test acc: {0:P1}" -f [double]$data.test_metrics.accuracy
            } else { "" }
            Write-Host ("     ✅ {0,-38} 20/20{1}" -f $modelName, $acc) -ForegroundColor Green
            $totalDone++
        } elseif ($status -eq 'running') {
            $filled  = [math]::Floor($epochs)
            $bar     = ("█" * $filled) + ("░" * (20 - $filled))
            $pct     = [math]::Round($epochs / 20 * 100)
            Write-Host ("     ⏳ {0,-38} {1,2}/20 [{2}] {3}%" -f $modelName, $epochs, $bar, $pct) -ForegroundColor Yellow
            $allComplete = $false
        } else {
            Write-Host ("     ⚠️  {0,-38} {1,2}/20  status={2}" -f $modelName, $epochs, $status) -ForegroundColor DarkYellow
            $allComplete = $false
        }
    } else {
        Write-Host ("     ⬜ {0,-38} Not started yet" -f $modelName) -ForegroundColor DarkGray
        $allComplete = $false
    }
}

Write-Host ""
if ($allComplete -and $totalDone -eq 6) {
    Write-Host "  🏁 ALL 6 MODELS COMPLETE — Full database trained!" -ForegroundColor Green
} else {
    Write-Host ("  ⏳ {0}/6 models complete" -f $totalDone) -ForegroundColor Yellow
}

# ── TFRecords progress ────────────────────────────────────────
Write-Host ""
Write-Host "  📁 TFRecord Data Built So Far:" -ForegroundColor Cyan
$tfDir = Join-Path $root "artifacts\tfrecords-contextual"
foreach ($tf in $timeframes) {
    $tfPath = Join-Path $tfDir "timeframe=$tf"
    if (Test-Path $tfPath) {
        $count = (Get-ChildItem $tfPath -Directory).Count
        Write-Host ("     timeframe={0,-5}  {1,4} symbols" -f $tf, $count) -ForegroundColor DarkGray
    } else {
        Write-Host ("     timeframe={0,-5}  not built yet" -f $tf) -ForegroundColor DarkGray
    }
}

# ── Log tail ─────────────────────────────────────────────────
Write-Host ""
Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor DarkGray
Write-Host "  📝 Last 30 lines of training log:" -ForegroundColor Cyan
Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor DarkGray

if (Test-Path $logFile) {
    Get-Content $logFile -Tail 30 | ForEach-Object {
        if ($_ -like "*ERROR*" -or $_ -like "*FAILED*") {
            Write-Host "  $_" -ForegroundColor Red
        } elseif ($_ -like "*ALL DONE*" -or $_ -like "*DONE*") {
            Write-Host "  $_" -ForegroundColor Green
        } elseif ($_ -like "*START*" -or $_ -like "*══*") {
            Write-Host "  $_" -ForegroundColor Cyan
        } elseif ($_ -like "*SKIP*") {
            Write-Host "  $_" -ForegroundColor DarkGreen
        } else {
            Write-Host "  $_" -ForegroundColor DarkGray
        }
    }
} else {
    Write-Host "  (no log yet — run start_train_full.ps1 first)" -ForegroundColor DarkGray
}

Write-Host ""
Write-Host "  Full log : $logFile" -ForegroundColor DarkGray
Write-Host "  Stop     : .\stop_train_full.ps1" -ForegroundColor DarkGray
Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor DarkGray
Write-Host ""
