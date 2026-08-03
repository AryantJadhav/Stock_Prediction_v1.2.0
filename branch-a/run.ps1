$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$venv = Join-Path $root '.venv-tf'
$python = Join-Path $venv 'Scripts\python.exe'
$sitePackages = Join-Path $venv 'Lib\site-packages'
$marker = Join-Path $venv '.dependencies-ready'

if (-not (Test-Path $python)) {
    # The local Python has base pip but no ensurepip in venv; package files are
    # still isolated in this environment's site-packages directory.
    py -3.13 -m venv --without-pip $venv
}
if (-not (Test-Path $marker)) {
    py -3.13 -m pip install --target $sitePackages -r (Join-Path $root 'requirements-tfrecord.txt')
    New-Item -ItemType File -Path $marker -Force | Out-Null
}

Push-Location $root
try {
    & $python -m app.sandbox_test
} finally {
    Pop-Location
}
