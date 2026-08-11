[CmdletBinding()]
param(
    [string]$Tables = 'TRIVENI',
    [string]$Timeframes = '3m,5m,15m,45m,1h,1d',
    [int]$Epochs = 20,
    [int]$MaxRows = 0,
    [string]$ExperimentName = '',
    [string]$MySqlHost,
    [int]$MySqlPort = 3306,
    [int]$CompanyIdFrom = 0,
    [int]$CompanyIdTo = 0
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
if ($MaxRows -lt 0) { throw 'MaxRows must be zero (all rows) or a positive number.' }
if ($ExperimentName -and $ExperimentName -notmatch '^[A-Za-z0-9_-]+$') { throw 'ExperimentName may contain only letters, numbers, hyphens, and underscores.' }
$hasCompanyRange = $CompanyIdFrom -gt 0 -or $CompanyIdTo -gt 0
if ($hasCompanyRange) {
    if ($CompanyIdFrom -lt 1 -or $CompanyIdTo -lt $CompanyIdFrom) { throw 'Use a valid company-ID range, for example -CompanyIdFrom 1 -CompanyIdTo 20.' }
    $Tables = "__COMPANY_ID_RANGE:$CompanyIdFrom`:$CompanyIdTo`__"
}
$linuxRoot = (& wsl -d Ubuntu-24.04 -- wslpath -a $root).Trim()
if (-not $linuxRoot) { throw 'Ubuntu-24.04 is not available. Open Ubuntu once and complete its first-run account setup.' }
if (-not $MySqlHost) {
    $route = (& wsl -d Ubuntu-24.04 -- ip route show default).Trim()
    if ($route -notmatch 'default via\s+(\S+)') { throw 'Could not determine the Windows host address from Ubuntu WSL2.' }
    $MySqlHost = $Matches[1]
}
foreach ($required in 'BRANCH_A_MYSQL_DATABASE','BRANCH_A_MYSQL_USER') {
    if (-not [Environment]::GetEnvironmentVariable($required)) { throw "Set `$env:$required before training." }
}
if (-not [Environment]::GetEnvironmentVariable('BRANCH_A_MYSQL_PASSWORD')) {
    $securePassword = Read-Host 'MySQL password' -AsSecureString
    $passwordPtr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($securePassword)
    try { $env:BRANCH_A_MYSQL_PASSWORD = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($passwordPtr) }
    finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($passwordPtr) }
}
$linuxRunner = "$linuxRoot/run_gpu_wsl.sh"
& wsl -d Ubuntu-24.04 -- env `
    "BRANCH_A_MYSQL_HOST=$MySqlHost" `
    "BRANCH_A_MYSQL_PORT=$MySqlPort" `
    "BRANCH_A_MYSQL_DATABASE=$env:BRANCH_A_MYSQL_DATABASE" `
    "BRANCH_A_MYSQL_USER=$env:BRANCH_A_MYSQL_USER" `
    "BRANCH_A_MYSQL_PASSWORD=$env:BRANCH_A_MYSQL_PASSWORD" `
    bash $linuxRunner $Tables $Timeframes $Epochs $MaxRows $ExperimentName
exit $LASTEXITCODE
