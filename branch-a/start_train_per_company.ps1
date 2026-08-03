# ==============================================================
#  start_train_per_company.ps1
#
#  Launches per-company training in WSL2 as a background
#  nohup process. RTX 4090 keeps training even after you
#  close this terminal or shut down PowerShell.
#
#  Re-run anytime — fully resumable from last checkpoint.
# ==============================================================
[CmdletBinding()]
param(
    [string]$MySqlHost = "",
    [int]   $MySqlPort = 3306
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path

$linuxRoot = (& wsl -d Ubuntu-24.04 -- wslpath -a $root).Trim()
if (-not $linuxRoot) { throw 'Ubuntu-24.04 WSL is not available.' }

Write-Host ""
Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor DarkGray
Write-Host "  Branch A | PER-COMPANY Training Launcher" -ForegroundColor White
Write-Host "  ~500 companies × 6 timeframes  •  RTX 4090" -ForegroundColor DarkGray
Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor DarkGray
Write-Host ""

# ── Auto-detect MySQL host ────────────────────────────────────
if (-not $MySqlHost) {
    $route = (& wsl -d Ubuntu-24.04 -- ip route show default).Trim()
    if ($route -notmatch 'default via\s+(\S+)') { throw 'Could not detect Windows host IP. Pass -MySqlHost explicitly.' }
    $MySqlHost = $Matches[1]
    Write-Host "  Auto-detected MySQL host : $MySqlHost" -ForegroundColor Cyan
}

# ── Credentials ───────────────────────────────────────────────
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

# ── Write .env.training ───────────────────────────────────────
$envFile = Join-Path $root ".env.training"
@"
BRANCH_A_MYSQL_HOST=$MySqlHost
BRANCH_A_MYSQL_PORT=$MySqlPort
BRANCH_A_MYSQL_DATABASE=$env:BRANCH_A_MYSQL_DATABASE
BRANCH_A_MYSQL_USER=$env:BRANCH_A_MYSQL_USER
BRANCH_A_MYSQL_PASSWORD=$env:BRANCH_A_MYSQL_PASSWORD
"@ | Set-Content $envFile -Encoding UTF8
Write-Host "  Credentials saved → .env.training" -ForegroundColor Green

# ── Log / PID paths ───────────────────────────────────────────
$logDir  = Join-Path $root "logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$logFile = "$linuxRoot/logs/training_per_company.log"
$pidFile = "$linuxRoot/logs/training_per_company.pid"

# ── Kill any old run ──────────────────────────────────────────
Write-Host "  Checking for previous process..." -ForegroundColor Cyan
& wsl -d Ubuntu-24.04 -- bash -c @"
if [ -f '$pidFile' ]; then
  OLD=`$(cat '$pidFile')
  kill -0 "`$OLD" 2>/dev/null && kill "`$OLD" && echo "  Stopped old PID `$OLD"
  rm -f '$pidFile'
fi
"@

# ── Launch ────────────────────────────────────────────────────
Write-Host "  Launching per-company worker (nohup)..." -ForegroundColor Cyan
& wsl -d Ubuntu-24.04 -- bash -c @"
chmod +x '$linuxRoot/train_per_company_worker.sh'
cd '$linuxRoot'
nohup bash train_per_company_worker.sh >> '$logFile' 2>&1 &
echo `$! > '$pidFile'
echo `$!
"@

Start-Sleep -Milliseconds 800
$pidVal = (& wsl -d Ubuntu-24.04 -- bash -c "cat '$pidFile' 2>/dev/null || echo '?'").Trim()
$alive  = (& wsl -d Ubuntu-24.04 -- bash -c "kill -0 $pidVal 2>/dev/null && echo yes || echo no").Trim()

Write-Host ""
Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor DarkGray
if ($alive -eq "yes") {
    Write-Host "  ✅  Training is RUNNING  (PID: $pidVal)" -ForegroundColor Green
} else {
    Write-Host "  ⚠️   Check the log — process may not have started." -ForegroundColor Yellow
}
Write-Host ""
Write-Host "  ✅  Close this terminal — RTX 4090 keeps training." -ForegroundColor Green
Write-Host ""
Write-Host "  Monitor : .\monitor_train_per_company.ps1" -ForegroundColor Cyan
Write-Host "  Stop    : .\stop_train_per_company.ps1" -ForegroundColor Cyan
Write-Host "  Log     : $root\logs\training_per_company.log" -ForegroundColor Cyan
Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor DarkGray
Write-Host ""
