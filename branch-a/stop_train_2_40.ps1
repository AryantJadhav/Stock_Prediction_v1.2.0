# ==============================================================
#  stop_train_2_40.ps1
#  Gracefully stops the background training process.
#  Safe to run — won't corrupt models (checkpoints are safe).
#  Re-run start_train_2_40.ps1 to resume from last checkpoint.
# ==============================================================
$root     = Split-Path -Parent $MyInvocation.MyCommand.Path
$logDir   = Join-Path $root "logs"
$pidFile  = Join-Path $logDir "training_2_40.pid"
$linuxPid = (& wsl -d Ubuntu-24.04 -- wslpath -a $pidFile 2>$null).Trim()

Write-Host ""
Write-Host "  🛑 Stopping training worker..." -ForegroundColor Yellow

$result = (& wsl -d Ubuntu-24.04 -- bash -c @"
if [ -f '$linuxPid' ]; then
  PID=\$(cat '$linuxPid')
  if kill -0 "\$PID" 2>/dev/null; then
    kill "\$PID"
    echo "stopped:\$PID"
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
    Write-Host "  ✅ Process $pid stopped." -ForegroundColor Green
    Write-Host ""
    Write-Host "  Checkpoints are safe. Resume anytime with:" -ForegroundColor Cyan
    Write-Host "     .\start_train_2_40.ps1" -ForegroundColor White
} elseif ($result -eq "not_running") {
    Write-Host "  ℹ️  Process was not running (may have finished or crashed)." -ForegroundColor DarkGray
} else {
    Write-Host "  ℹ️  No PID file found — training may not have been started." -ForegroundColor DarkGray
}
Write-Host ""
