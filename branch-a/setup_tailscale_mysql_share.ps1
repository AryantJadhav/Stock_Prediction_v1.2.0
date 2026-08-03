[CmdletBinding()]
param(
    [string]$Database = 'stock_data',
    [string]$AdminUser = 'root',
    [string]$ReaderUser = 'branch_a_tailscale_reader'
)

$ErrorActionPreference = 'Stop'

if (-not ([Security.Principal.WindowsPrincipal] [Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'Open PowerShell as Administrator, then run this script again.'
}

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $root '.venv-tf312\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw 'Run .\branch-a\start_py312.ps1 first.' }

function Read-PlainPassword([string]$Prompt) {
    $secure = Read-Host $Prompt -AsSecureString
    $pointer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
    try { return [Runtime.InteropServices.Marshal]::PtrToStringBSTR($pointer) }
    finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($pointer) }
}

$env:BRANCH_A_MYSQL_ADMIN_PASSWORD = Read-PlainPassword 'MySQL administrator password'
$env:BRANCH_A_MYSQL_READER_PASSWORD = Read-PlainPassword 'New password for the remote read-only account'
Push-Location $root
try {
    & $python -m app.setup_wsl_mysql_reader --database $Database --admin-user $AdminUser --reader-user $ReaderUser --reader-host '100.%'
    if ($LASTEXITCODE -ne 0) {
        throw 'MySQL rejected the administrator login or could not create the remote reader. No remote MySQL access was configured.'
    }
    $ruleName = 'Branch A MySQL from Tailscale only'
    Get-NetFirewallRule -DisplayName $ruleName -ErrorAction SilentlyContinue | Remove-NetFirewallRule
    New-NetFirewallRule -DisplayName $ruleName -Direction Inbound -Action Allow -Protocol TCP -LocalPort 3306 -RemoteAddress '100.64.0.0/10' -Profile Any | Out-Null
    Write-Host 'PASS: Tailscale-only MySQL reader and firewall rule are ready.'
    Write-Host 'Receiver host: 100.82.104.64  port: 3306  database:' $Database ' user:' $ReaderUser
} finally {
    Remove-Item Env:BRANCH_A_MYSQL_ADMIN_PASSWORD -ErrorAction SilentlyContinue
    Remove-Item Env:BRANCH_A_MYSQL_READER_PASSWORD -ErrorAction SilentlyContinue
    Pop-Location
}
