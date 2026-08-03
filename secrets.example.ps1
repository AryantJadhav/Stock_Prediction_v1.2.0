<#
    Template for secrets.local.ps1 (which is gitignored and must never be committed).

    Copy this file to secrets.local.ps1, fill in the real values, and start.ps1
    will load it automatically.

    APP_ENCRYPTION_KEY protects the Sharekhan secret key and access token stored
    in Supabase. Generate one ONCE and keep it: if it changes, everything
    previously encrypted with the old key becomes unreadable and has to be
    re-entered.

        [Convert]::ToBase64String((1..32|%{Get-Random -Max 256}))
#>

$env:SUPABASE_URL         = "https://YOUR-PROJECT.supabase.co"
$env:SUPABASE_SERVICE_KEY = "your-supabase-secret-key"
$env:APP_ENCRYPTION_KEY   = "your-base64-32-byte-key"
