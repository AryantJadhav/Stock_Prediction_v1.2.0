param(
    [Parameter(Mandatory = $true)][string]$Tables,
    [string]$Timeframes = '3m,5m,15m,45m,1h,1d',
    [int]$Epochs = 20
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $root '.venv-tf312\Scripts\python.exe'
if (-not (Test-Path $python)) { throw 'Run .\start_py312.ps1 first.' }
foreach ($required in 'BRANCH_A_MYSQL_HOST','BRANCH_A_MYSQL_DATABASE','BRANCH_A_MYSQL_USER','BRANCH_A_MYSQL_PASSWORD') {
    if (-not [Environment]::GetEnvironmentVariable($required)) { throw "Set `$env:$required before training." }
}
Push-Location $root
try {
    & $python -m app.resumable_contextual_tfrecord_builder --tables $Tables --timeframes $Timeframes --output artifacts\tfrecords-contextual
    foreach ($timeframe in $Timeframes.Split(',')) {
        $clean = $timeframe.Trim()
        & $python -m app.resumable_contextual_training_v2 --data-dir artifacts\tfrecords-contextual --timeframe $clean --output "artifacts\models\contextual_branch_a_$clean.keras" --epochs $Epochs
    }
} finally {
    Pop-Location
}
