# ==============================================================
#  stop_train_full.ps1
#  Gracefully stops the full-database training process.
#  Checkpoints are safe — re-run start_train_full.ps1 to resume.
# ==============================================================
$root    = Split-Path -Parent $MyInvocation.MyCommand.Path
$logDir  = Join-Path $root "logs"
$pidFile = Join-Path $logDir "training_full.pid"
$linuxPid = (& wsl -d Ubuntu-24.04 -- wslpath -a $pidFile 2>$null).Trim()

Write-Host ""
Write-Host "  🛑 Stopping full-database training worker..." -ForegroundColor Yellow

$result = (& wsl -d Ubuntu-24.04 -- bash -c @"
if [ -f '$linuxPid' ]; then
  PID=`$(cat '$linuxPid')
  if kill -0 "`$PID" 2>/dev/null; then
    kill "`$PID"
    echo "stopped:`$PID"
  else
    echo "not_running"
  fi
  rm -f '$linuxPid'
else
  echo "no_pidfile"
fi
"@).Trim()

if ($result -like "stopped:*") {
    $pid = $result.Split(":")[1]
    Write-Host "  ✅ Process $pid stopped cleanly." -ForegroundColor Green
    Write-Host ""
    Write-Host "  All checkpoints are safe." -ForegroundColor Cyan
    Write-Host "  Resume anytime with: .\start_train_full.ps1" -ForegroundColor Cyan
} elseif ($result -eq "not_running") {
    Write-Host "  ℹ️  Process had already stopped (finished or crashed)." -ForegroundColor DarkGray
    Write-Host "     Check: .\monitor_train_full.ps1" -ForegroundColor Yellow
} else {
    Write-Host "  ℹ️  No PID file — training was not running." -ForegroundColor DarkGray
}
Write-Host ""
