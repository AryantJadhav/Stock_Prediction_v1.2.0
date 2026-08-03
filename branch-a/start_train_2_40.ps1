# ==============================================================
#  start_train_2_40.ps1
#  Run this ONCE from PowerShell (Windows).
#  It writes your MySQL credentials to .env.training and
#  launches the training worker inside WSL2 with nohup —
#  so your RTX 4090 keeps training even after you close
#  this terminal or log off Windows.
# ==============================================================
[CmdletBinding()]
param(
    [string]$MySqlHost  = "",      # Leave blank = auto-detect Windows IP from WSL
    [int]   $MySqlPort  = 3306
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path

# ── Resolve the Linux path of this directory ─────────────────
$linuxRoot = (& wsl -d Ubuntu-24.04 -- wslpath -a $root).Trim()
if (-not $linuxRoot) { throw 'Ubuntu-24.04 WSL is not available. Open Ubuntu once and finish first-run setup.' }

# ── Auto-detect Windows host IP if not supplied ───────────────
if (-not $MySqlHost) {
    $route = (& wsl -d Ubuntu-24.04 -- ip route show default).Trim()
    if ($route -notmatch 'default via\s+(\S+)') { throw 'Could not detect Windows host IP from WSL. Pass -MySqlHost explicitly.' }
    $MySqlHost = $Matches[1]
    Write-Host "Auto-detected MySQL host: $MySqlHost" -ForegroundColor Cyan
}

# ── Collect MySQL credentials ─────────────────────────────────
foreach ($var in @('BRANCH_A_MYSQL_DATABASE', 'BRANCH_A_MYSQL_USER')) {
    if (-not [Environment]::GetEnvironmentVariable($var)) {
        throw "Set `$env:$var before running. Example: `$env:BRANCH_A_MYSQL_DATABASE = 'mydb'"
    }
}

if (-not $env:BRANCH_A_MYSQL_PASSWORD) {
    $secure = Read-Host "MySQL password for $env:BRANCH_A_MYSQL_USER" -AsSecureString
    $ptr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
    try   { $env:BRANCH_A_MYSQL_PASSWORD = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($ptr) }
    finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($ptr) }
}

# ── Write .env.training to the branch-a directory ────────────
$envFile = Join-Path $root ".env.training"
@"
BRANCH_A_MYSQL_HOST=$MySqlHost
BRANCH_A_MYSQL_PORT=$MySqlPort
BRANCH_A_MYSQL_DATABASE=$env:BRANCH_A_MYSQL_DATABASE
BRANCH_A_MYSQL_USER=$env:BRANCH_A_MYSQL_USER
BRANCH_A_MYSQL_PASSWORD=$env:BRANCH_A_MYSQL_PASSWORD
"@ | Set-Content $envFile -Encoding UTF8
Write-Host "Credentials saved to .env.training" -ForegroundColor Green

# ── Create log directory ──────────────────────────────────────
$logDir  = Join-Path $root "logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$logFile = "$linuxRoot/logs/training_2_40.log"
$pidFile = "$linuxRoot/logs/training_2_40.pid"

# ── Kill any previous stalled run ────────────────────────────
Write-Host "Checking for previous training process..." -ForegroundColor Cyan
& wsl -d Ubuntu-24.04 -- bash -c @"
if [ -f '$pidFile' ]; then
  OLD_PID=\$(cat '$pidFile')
  if kill -0 "\$OLD_PID" 2>/dev/null; then
    echo "  Stopping previous process PID \$OLD_PID..."
    kill "\$OLD_PID"
  fi
  rm -f '$pidFile'
fi
"@

# ── Make the worker executable and launch with nohup ─────────
Write-Host "Launching training worker in background (nohup)..." -ForegroundColor Cyan
& wsl -d Ubuntu-24.04 -- bash -c @"
chmod +x '$linuxRoot/train_2_40_worker.sh'
cd '$linuxRoot'
nohup bash train_2_40_worker.sh >> '$logFile' 2>&1 &
echo \$! > '$pidFile'
echo \$!
"@

$pid = Get-Content (Join-Path $logDir "training_2_40.pid") -ErrorAction SilentlyContinue
Start-Sleep -Milliseconds 500

Write-Host ""
Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor DarkGray
Write-Host "  Training started in background!" -ForegroundColor Green
Write-Host "  PID  : $pid" -ForegroundColor White
Write-Host "  Log  : $root\logs\training_2_40.log" -ForegroundColor White
Write-Host ""
Write-Host "  ✅ You can now CLOSE this terminal." -ForegroundColor Green
Write-Host "  ✅ RTX 4090 will keep training via WSL2." -ForegroundColor Green
Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor DarkGray
Write-Host ""
Write-Host "  Monitor anytime with:" -ForegroundColor Yellow
Write-Host "     .\monitor_train_2_40.ps1" -ForegroundColor Cyan
Write-Host ""
