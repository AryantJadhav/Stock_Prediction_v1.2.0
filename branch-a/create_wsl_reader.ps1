[CmdletBinding()]
param(
    [string]$Database = 'stock_data',
    [string]$AdminUser = 'root',
    [string]$ReaderUser = 'branch_a_reader'
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $root '.venv-tf312\Scripts\python.exe'
if (-not (Test-Path $python)) { throw 'Run .\branch-a\start_py312.ps1 first.' }

function Read-PlainPassword([string]$Prompt) {
    $secure = Read-Host $Prompt -AsSecureString
    $pointer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
    try { return [Runtime.InteropServices.Marshal]::PtrToStringBSTR($pointer) }
    finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($pointer) }
}

$env:BRANCH_A_MYSQL_ADMIN_PASSWORD = Read-PlainPassword 'MySQL administrator password'
$env:BRANCH_A_MYSQL_READER_PASSWORD = Read-PlainPassword 'New password for the Branch A read-only account'
Push-Location $root
try {
    & $python -m app.setup_wsl_mysql_reader --database $Database --admin-user $AdminUser --reader-user $ReaderUser
} finally {
    Remove-Item Env:BRANCH_A_MYSQL_ADMIN_PASSWORD -ErrorAction SilentlyContinue
    Remove-Item Env:BRANCH_A_MYSQL_READER_PASSWORD -ErrorAction SilentlyContinue
    Pop-Location
}
