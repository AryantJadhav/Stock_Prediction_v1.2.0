# ==============================================================
#  stop_train_per_company.ps1
#  Safely stops the per-company training process.
#  All checkpoints are preserved — resume by re-running start.
# ==============================================================
$root    = Split-Path -Parent $MyInvocation.MyCommand.Path
$pidFile = Join-Path $root "logs" "training_per_company.pid"
$linuxPid = (& wsl -d Ubuntu-24.04 -- wslpath -a $pidFile 2>$null).Trim()

Write-Host ""
Write-Host "  🛑 Stopping per-company training worker..." -ForegroundColor Yellow

$result = (& wsl -d Ubuntu-24.04 -- bash -c @"
if [ -f '$linuxPid' ]; then
  PID=`$(cat '$linuxPid')
  if kill -0 "`$PID" 2>/dev/null; then kill "`$PID"; echo "stopped:`$PID"
  else echo "not_running"; fi
  rm -f '$linuxPid'
else echo "no_pidfile"; fi
"@).Trim()

if ($result -like "stopped:*") {
    Write-Host "  ✅ Stopped (PID: $($result.Split(':')[1]))" -ForegroundColor Green
    Write-Host "  All checkpoints are safe." -ForegroundColor Cyan
    Write-Host "  Resume anytime: .\start_train_per_company.ps1" -ForegroundColor Cyan
} elseif ($result -eq "not_running") {
    Write-Host "  ℹ️  Process was not running (finished or crashed)." -ForegroundColor DarkGray
    Write-Host "     Check: .\monitor_train_per_company.ps1" -ForegroundColor Yellow
} else {
    Write-Host "  ℹ️  No PID file found." -ForegroundColor DarkGray
}
Write-Host ""
