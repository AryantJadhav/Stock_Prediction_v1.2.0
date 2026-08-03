# ==============================================================
#  monitor_train_2_40.ps1
#  Run anytime to see: is training running? which models done?
#  Shows live tail of the log file.
# ==============================================================
$ErrorActionPreference = 'SilentlyContinue'
$root     = Split-Path -Parent $MyInvocation.MyCommand.Path
$logDir   = Join-Path $root "logs"
$logFile  = Join-Path $logDir "training_2_40.log"
$pidFile  = Join-Path $logDir "training_2_40.pid"
$linuxLog = (& wsl -d Ubuntu-24.04 -- wslpath -a $logFile).Trim()
$linuxPid = (& wsl -d Ubuntu-24.04 -- wslpath -a $pidFile).Trim()

Write-Host ""
Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor DarkGray
Write-Host "  Branch A | Company 2-40 | Training Monitor" -ForegroundColor White
Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor DarkGray

# ── Process status ────────────────────────────────────────────
$isRunning = (& wsl -d Ubuntu-24.04 -- bash -c @"
if [ -f '$linuxPid' ]; then
  PID=\$(cat '$linuxPid')
  if kill -0 "\$PID" 2>/dev/null; then echo "yes:\$PID"; else echo "no"; fi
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
    Write-Host "     Run .\start_train_2_40.ps1 to start it." -ForegroundColor Yellow
}

# ── GPU status (nvidia-smi from WSL) ─────────────────────────
Write-Host ""
Write-Host "  🎮 GPU Status:" -ForegroundColor Cyan
$gpuInfo = (& wsl -d Ubuntu-24.04 -- nvidia-smi --query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits 2>$null).Trim()
if ($gpuInfo) {
    $parts = $gpuInfo -split ","
    Write-Host "     $($parts[0].Trim()) | Temp: $($parts[1].Trim())°C | Util: $($parts[2].Trim())% | VRAM: $($parts[3].Trim()) / $($parts[4].Trim()) MiB" -ForegroundColor White
} else {
    Write-Host "     nvidia-smi not available in WSL" -ForegroundColor DarkGray
}

# ── Model-by-model progress ───────────────────────────────────
Write-Host ""
Write-Host "  📊 Model Status (company_2_40):" -ForegroundColor Cyan

$timeframes   = @('3m','5m','15m','45m','1h','1d')
$modelDir     = Join-Path $root "artifacts\models"
$allComplete  = $true

foreach ($tf in $timeframes) {
    $modelName   = "contextual_branch_a_company_2_40_$tf"
    $progressFile = Join-Path $modelDir "$modelName.progress.json"
    $kerasFile    = Join-Path $modelDir "$modelName.keras"

    if (Test-Path $progressFile) {
        $data    = Get-Content $progressFile | ConvertFrom-Json
        $epochs  = $data.completed_epochs
        $status  = $data.status
        $hasFile = Test-Path $kerasFile

        if ($status -eq 'complete' -and $hasFile) {
            $acc = if ($data.test_metrics) { " | Acc: {0:P1}" -f $data.test_metrics.accuracy } else { "" }
            Write-Host ("     ✅ {0,-35} 20/20 epochs{1}" -f $modelName, $acc) -ForegroundColor Green
        } elseif ($status -eq 'running') {
            $bar = ("█" * $epochs) + ("░" * (20 - $epochs))
            Write-Host ("     ⏳ {0,-35} {1,2}/20 [{2}]" -f $modelName, $epochs, $bar) -ForegroundColor Yellow
            $allComplete = $false
        } else {
            Write-Host ("     ⚠️  {0,-35} {1,2}/20  status={2}" -f $modelName, $epochs, $status) -ForegroundColor DarkYellow
            $allComplete = $false
        }
    } else {
        Write-Host ("     ⬜ {0,-35} Not started" -f $modelName) -ForegroundColor DarkGray
        $allComplete = $false
    }
}

Write-Host ""
if ($allComplete) {
    Write-Host "  🏁 ALL 6 MODELS COMPLETE!" -ForegroundColor Green
} else {
    Write-Host "  ⏳ Training in progress..." -ForegroundColor Yellow
}

# ── Log tail ─────────────────────────────────────────────────
Write-Host ""
Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor DarkGray
Write-Host "  📝 Last 25 lines of training log:" -ForegroundColor Cyan
Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor DarkGray

if (Test-Path $logFile) {
    Get-Content $logFile -Tail 25 | ForEach-Object {
        if ($_ -like "*ERROR*" -or $_ -like "*FAILED*") {
            Write-Host "  $_" -ForegroundColor Red
        } elseif ($_ -like "*DONE*" -or $_ -like "*complete*" -or $_ -like "*ALL DONE*") {
            Write-Host "  $_" -ForegroundColor Green
        } elseif ($_ -like "*START*" -or $_ -like "*══*") {
            Write-Host "  $_" -ForegroundColor Cyan
        } else {
            Write-Host "  $_" -ForegroundColor DarkGray
        }
    }
} else {
    Write-Host "  (no log file yet — training hasn't started)" -ForegroundColor DarkGray
}

Write-Host ""
Write-Host "  Full log: $logFile" -ForegroundColor DarkGray
Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor DarkGray
Write-Host ""
