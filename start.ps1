<#
    StockPulse launcher.

    One command instead of the two-window dance: loads secrets, frees a stale
    port, builds if needed, starts the backend, WAITS until it actually answers,
    then launches the desktop app. The wait is the important part -- Electron
    loads its UI over http from the backend, so starting them together without
    a readiness check is what produced the recurring ERR_CONNECTION_REFUSED.

    Usage:
        .\start.ps1              normal start
        .\start.ps1 -Rebuild     force a clean rebuild first
        .\start.ps1 -BackendOnly skip the desktop app

    Secrets come from secrets.local.ps1 (gitignored) if present, otherwise from
    existing environment variables. Nothing sensitive lives in this file.
#>
param(
    [switch]$Rebuild,
    [switch]$BackendOnly,
    [switch]$Desktop      # launch the Electron app instead of the browser
)

$ErrorActionPreference = 'Stop'
$root     = $PSScriptRoot
$backend  = Join-Path $root 'backend'
$frontend = Join-Path $root 'frontend'
$jar      = Join-Path $backend 'target\backend-1.0.0.jar'
$port     = 8081
$baseUrl  = "http://localhost:$port"

function Info($text) { Write-Host "  $text" -ForegroundColor Cyan }
function Ok($text)   { Write-Host "  $text" -ForegroundColor Green }
function Warn($text) { Write-Host "  $text" -ForegroundColor Yellow }

Write-Host "`nStockPulse" -ForegroundColor White
Write-Host ("-" * 52)

# --- secrets ---------------------------------------------------------------
# Kept out of this script so it stays committable. Create secrets.local.ps1
# from secrets.example.ps1 and fill in your own values.
$secretsFile = Join-Path $root 'secrets.local.ps1'
if (Test-Path $secretsFile) {
    . $secretsFile
    Info "Loaded secrets.local.ps1"
} else {
    Warn "No secrets.local.ps1 - relying on existing environment variables"
}

foreach ($name in 'SUPABASE_URL', 'SUPABASE_SERVICE_KEY', 'APP_ENCRYPTION_KEY') {
    if (-not [Environment]::GetEnvironmentVariable($name)) {
        Warn "$name is not set - cloud credential storage will be disabled"
    }
}

# --- free the port ---------------------------------------------------------
# Only kills what is actually holding this port, rather than every java.exe on
# the machine, which would take down unrelated work.
$holders = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
foreach ($holder in $holders) {
    $process = Get-Process -Id $holder.OwningProcess -ErrorAction SilentlyContinue
    if ($process) {
        Info "Stopping previous backend (PID $($process.Id))"
        Stop-Process -Id $process.Id -Force
        Start-Sleep -Milliseconds 700
    }
}

# --- build -----------------------------------------------------------------
if ($Rebuild -or -not (Test-Path $jar)) {
    Info "Building backend..."
    Push-Location $backend
    try {
        & mvn clean package -DskipTests -q
        if ($LASTEXITCODE -ne 0) { throw "Maven build failed - see output above" }
    } finally { Pop-Location }
    Ok "Build complete"
} else {
    Info "Using existing jar (pass -Rebuild to force a rebuild)"
}

# --- start backend ---------------------------------------------------------
Info "Starting backend on port $port..."
# Output goes to a log rather than a minimized window: when startup fails, the
# reason has to be readable, and a minimized window that vanishes on exit takes
# the stack trace with it.
$logFile = Join-Path $backend 'backend.log'
$errFile = Join-Path $backend 'backend.err.log'
# The jar path must be quoted: this project lives under "Stock Predictor", and
# an unquoted argument splits at the space, so java only ever sees "D:\Coding\Stock".
$backendProcess = Start-Process -FilePath 'java' -ArgumentList '-jar', "`"$jar`"" `
    -WorkingDirectory $backend -PassThru -WindowStyle Hidden `
    -RedirectStandardOutput $logFile -RedirectStandardError $errFile

# Poll until it answers. A fixed sleep would either waste time or race on a
# slow machine; polling adapts to whatever the startup actually takes.
$ready = $false
foreach ($attempt in 1..60) {
    if ($backendProcess.HasExited) {
        Write-Host "`n  Backend failed to start. Last lines of its output:" -ForegroundColor Red
        foreach ($file in $logFile, $errFile) {
            if ((Test-Path $file) -and (Get-Item $file).Length -gt 0) {
                Write-Host "  --- $(Split-Path $file -Leaf) ---" -ForegroundColor DarkGray
                Get-Content $file -Tail 25 | ForEach-Object { Write-Host "  $_" -ForegroundColor Gray }
            }
        }
        throw "Backend exited during startup (code $($backendProcess.ExitCode)). See output above."
    }
    try {
        Invoke-RestMethod "$baseUrl/api/auth/status" -TimeoutSec 2 | Out-Null
        $ready = $true
        break
    } catch { Start-Sleep -Milliseconds 500 }
}
if (-not $ready) { throw "Backend did not respond within 30s. Run 'java -jar $jar' directly to see why." }
Ok "Backend ready at $baseUrl"

try {
    $storage = Invoke-RestMethod "$baseUrl/api/broker/storage-status" -TimeoutSec 5
    if ($storage.supabaseConfigured -and $storage.encryptionConfigured) {
        Ok "Cloud credential storage active"
    } else {
        Warn "Cloud storage off (supabase=$($storage.supabaseConfigured) encryption=$($storage.encryptionConfigured))"
    }
} catch { Warn "Could not read storage status" }

if ($BackendOnly) {
    Write-Host "`nBackend running. Sign-in page: $baseUrl/login.html`n"
    return
}

# --- open the app ----------------------------------------------------------
if ($Desktop) {
    Info "Launching desktop app..."
    Push-Location $frontend
    try { & npm start } finally { Pop-Location }
    Write-Host "`nDesktop app closed. Backend still running (PID $($backendProcess.Id))." -ForegroundColor DarkGray
} else {
    $loginUrl = "$baseUrl/login.html"
    # Prefer Chrome by name, since Clerk and the charting library are developed
    # against it; fall back to whatever the system browser is if it is absent.
    $chrome = @(
        "$env:ProgramFiles\Google\Chrome\Application\chrome.exe",
        "${env:ProgramFiles(x86)}\Google\Chrome\Application\chrome.exe",
        "$env:LOCALAPPDATA\Google\Chrome\Application\chrome.exe"
    ) | Where-Object { Test-Path $_ } | Select-Object -First 1

    if ($chrome) {
        Info "Opening in Chrome..."
        Start-Process -FilePath $chrome -ArgumentList $loginUrl
    } else {
        Warn "Chrome not found - using the default browser"
        Start-Process $loginUrl
    }
    Ok "App open at $loginUrl"
}

Write-Host "`nBackend PID $($backendProcess.Id) - stop with: Stop-Process -Id $($backendProcess.Id)" -ForegroundColor DarkGray
Write-Host "Run with -Desktop for the Electron window instead.`n" -ForegroundColor DarkGray
