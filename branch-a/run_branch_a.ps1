param(
    [Parameter(Mandatory = $true)][string]$Tables,
    [string]$Timeframes = '3m,5m,15m,45m,1h,1d',
    [int]$Epochs = 20
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$venv = Join-Path $root '.venv-tf'
$python = Join-Path $venv 'Scripts\python.exe'
if (-not (Test-Path $python)) {
    throw 'Run .\run_sandbox.ps1 once to create and validate the Branch A environment.'
}
foreach ($required in 'BRANCH_A_MYSQL_HOST','BRANCH_A_MYSQL_DATABASE','BRANCH_A_MYSQL_USER','BRANCH_A_MYSQL_PASSWORD') {
    if (-not [Environment]::GetEnvironmentVariable($required)) { throw "Set `$env:$required before training." }
}
Push-Location $root
try {
    & $python -m app.tfrecord_builder --tables $Tables --timeframes $Timeframes --output artifacts\tfrecords
    foreach ($timeframe in $Timeframes.Split(',')) {
        $clean = $timeframe.Trim()
        & $python -m app.tensorflow_training --data-dir artifacts\tfrecords --timeframe $clean --output "artifacts\models\branch_a_$clean.keras" --epochs $Epochs
    }
} finally {
    Pop-Location
}
