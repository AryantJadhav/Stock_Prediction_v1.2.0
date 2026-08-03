# ==============================================================
#  start_train_full.ps1
#  Launches FULL DATABASE training (all companies, all timeframes)
#  in WSL2 as a background nohup process.
#
#  RTX 4090 keeps training even after you close this terminal.
#  Re-run anytime — it resumes from where it stopped.
# ==============================================================
[CmdletBinding()]
param(
    [string]$MySqlHost = "",   # Leave blank = auto-detect Windows IP from WSL
    [int]   $MySqlPort = 3306
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path

# ── Resolve the Linux (WSL) path of this directory ───────────
$linuxRoot = (& wsl -d Ubuntu-24.04 -- wslpath -a $root).Trim()
if (-not $linuxRoot) { throw 'Ubuntu-24.04 WSL is not available. Open Ubuntu once and finish first-run setup.' }

Write-Host ""
Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor DarkGray
Write-Host "  Branch A | FULL DATABASE Training Launcher" -ForegroundColor White
Write-Host "  All companies • All timeframes • RTX 4090" -ForegroundColor DarkGray
Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor DarkGray
Write-Host ""

# ── Auto-detect Windows host IP if not supplied ───────────────
if (-not $MySqlHost) {
    $route = (& wsl -d Ubuntu-24.04 -- ip route show default).Trim()
    if ($route -notmatch 'default via\s+(\S+)') { throw 'Could not detect Windows host IP from WSL. Pass -MySqlHost explicitly.' }
    $MySqlHost = $Matches[1]
    Write-Host "  Auto-detected MySQL host : $MySqlHost" -ForegroundColor Cyan
}

# ── Collect MySQL credentials ─────────────────────────────────
foreach ($var in @('BRANCH_A_MYSQL_DATABASE', 'BRANCH_A_MYSQL_USER')) {
    if (-not [Environment]::GetEnvironmentVariable($var)) {
        throw "Set `$env:$var first. Example: `$env:BRANCH_A_MYSQL_DATABASE = 'stock_data'"
    }
}

if (-not $env:BRANCH_A_MYSQL_PASSWORD) {
    $secure = Read-Host "  MySQL password for $env:BRANCH_A_MYSQL_USER" -AsSecureString
    $ptr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
    try   { $env:BRANCH_A_MYSQL_PASSWORD = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($ptr) }
    finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($ptr) }
}

# ── Write .env.training so worker can load credentials ───────
$envFile = Join-Path $root ".env.training"
@"
BRANCH_A_MYSQL_HOST=$MySqlHost
BRANCH_A_MYSQL_PORT=$MySqlPort
BRANCH_A_MYSQL_DATABASE=$env:BRANCH_A_MYSQL_DATABASE
BRANCH_A_MYSQL_USER=$env:BRANCH_A_MYSQL_USER
BRANCH_A_MYSQL_PASSWORD=$env:BRANCH_A_MYSQL_PASSWORD
"@ | Set-Content $envFile -Encoding UTF8
Write-Host "  Credentials saved → .env.training" -ForegroundColor Green

# ── Create log directory ──────────────────────────────────────
$logDir  = Join-Path $root "logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$logFile = "$linuxRoot/logs/training_full.log"
$pidFile = "$linuxRoot/logs/training_full.pid"

# ── Stop any previous stalled full-training run ───────────────
Write-Host "  Checking for previous training process..." -ForegroundColor Cyan
& wsl -d Ubuntu-24.04 -- bash -c @"
if [ -f '$pidFile' ]; then
  OLD_PID=`$(cat '$pidFile')
  if kill -0 "`$OLD_PID" 2>/dev/null; then
    echo "  Stopping previous PID `$OLD_PID..."
    kill "`$OLD_PID"
  fi
  rm -f '$pidFile'
fi
"@

# ── Make worker executable and launch with nohup ─────────────
Write-Host "  Launching training worker (nohup)..." -ForegroundColor Cyan
& wsl -d Ubuntu-24.04 -- bash -c @"
chmod +x '$linuxRoot/train_full_worker.sh'
cd '$linuxRoot'
nohup bash train_full_worker.sh >> '$logFile' 2>&1 &
echo `$! > '$pidFile'
echo "PID `$(cat '$pidFile')"
"@

Start-Sleep -Milliseconds 800

# ── Verify it started ─────────────────────────────────────────
$pidVal = (& wsl -d Ubuntu-24.04 -- bash -c "cat '$pidFile' 2>/dev/null || echo '?'").Trim()
$alive  = (& wsl -d Ubuntu-24.04 -- bash -c "kill -0 $pidVal 2>/dev/null && echo yes || echo no").Trim()

Write-Host ""
Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor DarkGray
if ($alive -eq "yes") {
    Write-Host "  ✅  Training is RUNNING  (PID: $pidVal)" -ForegroundColor Green
} else {
    Write-Host "  ⚠️   Process may not have started — check the log." -ForegroundColor Yellow
}
Write-Host ""
Write-Host "  ✅  You can now CLOSE this terminal." -ForegroundColor Green
Write-Host "  ✅  RTX 4090 keeps training via WSL2 nohup." -ForegroundColor Green
Write-Host ""
Write-Host "  📊  Monitor anytime:" -ForegroundColor Yellow
Write-Host "       .\monitor_train_full.ps1" -ForegroundColor Cyan
Write-Host ""
Write-Host "  📝  Log file:" -ForegroundColor Yellow
Write-Host "       $root\logs\training_full.log" -ForegroundColor Cyan
Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor DarkGray
Write-Host ""
