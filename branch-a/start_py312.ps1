$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$venv = Join-Path $root '.venv-tf312'
$python = Join-Path $venv 'Scripts\python.exe'
$sitePackages = Join-Path $venv 'Lib\site-packages'

if (-not (Test-Path $python)) {
    # Keep packages isolated even when venv cannot bootstrap its own pip.
    py -3.12 -m venv --without-pip $venv
}
if (-not (Test-Path (Join-Path $sitePackages 'tensorflow'))) {
    py -3.12 -m pip install --target $sitePackages -r (Join-Path $root 'requirements-tfrecord.txt')
    if ($LASTEXITCODE -ne 0) { throw 'Python 3.12 dependency installation failed.' }
}

Push-Location $root
try {
    & $python -m app.sandbox_test
} finally {
    Pop-Location
}
