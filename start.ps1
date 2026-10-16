<#
    StockPulse launcher (Python backend).

    One command: loads secrets, frees a stale port, makes sure the Python
    environment exists, starts the backend, WAITS until it actually answers,
    then opens the app in a standalone Chrome window.

    Usage:
        .\start.ps1               normal start
        .\start.ps1 -Reinstall    reinstall Python AND npm dependencies, and rebuild the UI
        .\start.ps1 -BackendOnly  start the API only, open nothing
        .\start.ps1 -Tab          open a normal browser tab instead of an app window

    Secrets come from secrets.local.ps1 (gitignored) if present, otherwise from
    existing environment variables. Nothing sensitive lives in this file.
#>
param(
    [switch]$Reinstall,
    [switch]$BackendOnly,
    [switch]$Tab
)

$ErrorActionPreference = 'Stop'
$root     = $PSScriptRoot
$backend  = Join-Path $root 'backend'
$frontend = Join-Path $root 'frontend'
$python   = Join-Path $backend '.venv\Scripts\python.exe'
$port     = 8081
$baseUrl  = "http://localhost:$port"     # what the browser opens: Clerk allows this origin
# What THIS SCRIPT polls. The server binds 127.0.0.1 only, and PowerShell tries
# IPv6 (::1) first for "localhost", which costs about 2s per request -- exactly
# the poll timeout, so every probe timed out and the launcher never saw a
# server that was already up.
$probeUrl = "http://127.0.0.1:$port"

function Info($text) { Write-Host "  $text" -ForegroundColor Cyan }
function Ok($text)   { Write-Host "  $text" -ForegroundColor Green }
function Warn($text) { Write-Host "  $text" -ForegroundColor Yellow }

Write-Host "`nStockPulse" -ForegroundColor White
Write-Host ("-" * 52)

# --- secrets ---------------------------------------------------------------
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

# --- a stale server on the port is the usual cause of "address in use" ------
$holders = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
foreach ($holder in $holders) {
    $process = Get-Process -Id $holder.OwningProcess -ErrorAction SilentlyContinue
    if ($process) {
        Info "Stopping previous backend (PID $($process.Id))"
        Stop-Process -Id $process.Id -Force
        Start-Sleep -Milliseconds 700
    }
}

# --- python environment ----------------------------------------------------
if (-not (Test-Path $python)) {
    Info "Creating Python environment (first run only)..."
    & python -m venv (Join-Path $backend '.venv')
    if ($LASTEXITCODE -ne 0) { throw "Could not create a virtual environment - is Python 3.11+ on PATH?" }
    $Reinstall = $true
}
if ($Reinstall) {
    Info "Installing dependencies..."
    & $python -m pip install -q --upgrade pip
    & $python -m pip install -q -r (Join-Path $backend 'requirements.txt')
    if ($LASTEXITCODE -ne 0) { throw "pip install failed - see output above" }
    Ok "Dependencies installed"
}

# --- the UI (React + Vite, built into frontend\dist, which the backend serves) ----
# Built when missing or when any source file is newer than the last build, so an edit is never
# silently absent from what the window shows.
$distIndex = Join-Path $frontend 'dist\index.html'
$needBuild = $Reinstall -or -not (Test-Path $distIndex)
if (-not $needBuild) {
    $built = (Get-Item $distIndex).LastWriteTime
    $sources = @(Get-ChildItem (Join-Path $frontend 'src') -Recurse -File) + @(Get-Item (Join-Path $frontend 'index.html'), (Join-Path $frontend 'package.json'), (Join-Path $frontend 'vite.config.ts'))
    $needBuild = [bool]($sources | Where-Object { $_.LastWriteTime -gt $built } | Select-Object -First 1)
}
if ($needBuild) {
    if (Get-Command npm -ErrorAction SilentlyContinue) {
        Push-Location $frontend
        try {
            if ($Reinstall -or -not (Test-Path (Join-Path $frontend 'node_modules'))) {
                Info "Installing UI dependencies..."
                # cmd /c merges stderr: Vite and npm print progress there, and PowerShell's strict
                # error mode would otherwise treat that as a failure. The exit code is what counts.
                & cmd /c "npm install --no-audit --no-fund --loglevel=error 2>&1"
                if ($LASTEXITCODE -ne 0) { throw "npm install failed - see output above" }
            }
            Info "Building the UI..."
            & cmd /c "npm run build --silent 2>&1"
            if ($LASTEXITCODE -ne 0) { throw "UI build failed - see output above" }
            Ok "UI built"
        } finally { Pop-Location }
    } else {
        Warn "npm not found - install Node.js to build the UI. The API will still start."
    }
}

# --- backend ---------------------------------------------------------------
Info "Starting backend on port $port..."
$logFile = Join-Path $backend 'backend.log'
$errFile = Join-Path $backend 'backend.err.log'
$backendProcess = Start-Process -FilePath $python -ArgumentList '-m', 'app' `
    -WorkingDirectory $backend -PassThru -WindowStyle Hidden `
    -RedirectStandardOutput $logFile -RedirectStandardError $errFile

# Wait for it to ANSWER, not merely to have been launched: the app loads over
# http from the backend, so opening the window early is what produced the old
# ERR_CONNECTION_REFUSED.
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
        Invoke-RestMethod "$probeUrl/api/health" -TimeoutSec 2 | Out-Null
        $ready = $true
        break
    } catch { Start-Sleep -Milliseconds 500 }
}
if (-not $ready) { throw "Backend did not respond within 30s. Run '$python -m app' in $backend to see why." }
Ok "Backend ready at $baseUrl"

try {
    $storage = Invoke-RestMethod "$probeUrl/api/broker/storage-status" -TimeoutSec 5
    if ($storage.supabaseConfigured -and $storage.encryptionConfigured) {
        Ok "Cloud credential storage active"
    } else {
        Warn "Cloud storage off (supabase=$($storage.supabaseConfigured) encryption=$($storage.encryptionConfigured))"
    }
} catch { Warn "Could not read storage status" }

# --- prediction service (decision layer) -----------------------------------
# Answers the Prediction panel (Intraday / Short Term / Long Term) from the latest decision-layer
# run (python -m assembler.decision.live). Optional: without it the panel just says no service runs.
$modelPython = Join-Path $root 'branch-c\.venv\Scripts\python.exe'
$serviceUp = $false
try { Invoke-RestMethod 'http://127.0.0.1:8100/health' -TimeoutSec 2 | Out-Null; $serviceUp = $true } catch {}
if ($serviceUp) {
    Ok "Prediction service already running on port 8100"
} elseif ((Test-Path $modelPython) -and (Test-Path (Join-Path $root 'assembler\decision\service.py'))) {
    $serviceLogs = Join-Path $root 'assembler\artifacts\live'
    New-Item -ItemType Directory -Force -Path $serviceLogs | Out-Null
    $serviceProcess = Start-Process -FilePath $modelPython -ArgumentList '-m', 'assembler.decision.service', '--port', '8100' `
        -WorkingDirectory $root -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $serviceLogs 'service.log') -RedirectStandardError (Join-Path $serviceLogs 'service.err.log')
    Ok "Prediction service started (PID $($serviceProcess.Id)) on port 8100"
} else {
    Warn "Prediction service not started (branch-c\.venv or assembler\decision\service.py missing)"
}

# --- live intraday decisions -----------------------------------------------
# Every 5 minutes in market hours: today's recorded bars -> Branches D, E -> the 5, 15 and 45 minute
# intraday models. It sleeps outside 09:20-15:25 IST. Skipped if one is already running.
$intradayRunning = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -like '*assembler.decision.intraday_live*' }
if ($intradayRunning) {
    Ok "Intraday loop already running (PID $($intradayRunning[0].ProcessId))"
} elseif ((Test-Path $modelPython) -and (Test-Path (Join-Path $root 'assembler\decision\intraday_live.py'))) {
    $serviceLogs = Join-Path $root 'assembler\artifacts\live'
    New-Item -ItemType Directory -Force -Path $serviceLogs | Out-Null
    $intradayProcess = Start-Process -FilePath $modelPython -ArgumentList '-u', '-W', 'ignore', '-m', 'assembler.decision.intraday_live', '--loop' `
        -WorkingDirectory $root -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $serviceLogs 'intraday_loop.log') -RedirectStandardError (Join-Path $serviceLogs 'intraday_loop.err.log')
    Ok "Intraday loop started (PID $($intradayProcess.Id)); log: assembler\artifacts\live\intraday_loop.log"
}

$stopHint = "Backend PID $($backendProcess.Id) - stop with: Stop-Process -Id $($backendProcess.Id)"

if ($BackendOnly -or -not (Test-Path $distIndex)) {
    if (-not $BackendOnly) { Warn "The UI is not built (frontend\dist missing) - API only" }
    Write-Host "`nAPI docs: $baseUrl/api/docs"
    Write-Host "$stopHint`n" -ForegroundColor DarkGray
    return
}

# --- open the app ----------------------------------------------------------
$loginUrl = "$baseUrl/"      # the app sends signed-out visitors to /login itself
$chrome = @(
    "$env:ProgramFiles\Google\Chrome\Application\chrome.exe",
    "${env:ProgramFiles(x86)}\Google\Chrome\Application\chrome.exe",
    "$env:LOCALAPPDATA\Google\Chrome\Application\chrome.exe"
) | Where-Object { Test-Path $_ } | Select-Object -First 1

if ($chrome -and -not $Tab) {
    # --app opens a standalone window with no address bar or tabs: it looks and
    # behaves like a desktop app while staying an ordinary web page.
    Info "Opening the app window..."
    Start-Process -FilePath $chrome -ArgumentList "--app=$loginUrl"
} elseif ($chrome) {
    Start-Process -FilePath $chrome -ArgumentList $loginUrl
} else {
    Warn "Chrome not found - using the default browser"
    Start-Process $loginUrl
}
Ok "App open at $loginUrl"
Write-Host "`n$stopHint`n" -ForegroundColor DarkGray
