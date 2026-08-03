$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$venv = Join-Path $root '.venv-tf'

if (-not (Test-Path (Join-Path $venv 'Scripts\python.exe'))) {
    py -3.13 -m venv $venv
}

& (Join-Path $venv 'Scripts\python.exe') -m pip install --upgrade pip
& (Join-Path $venv 'Scripts\python.exe') -m pip install -r (Join-Path $root 'requirements-tfrecord.txt')
Push-Location $root
try {
    & (Join-Path $venv 'Scripts\python.exe') -m app.sandbox_test
} finally {
    Pop-Location
}
