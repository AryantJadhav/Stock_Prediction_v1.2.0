<#
.SYNOPSIS
  For every dataset folder on this PC: if Drive already has it, delete it here.
  If Drive does not, upload it.

.DESCRIPTION
  A standalone tidy-up pass. The builder does this automatically as it goes, but
  runs are interrupted -- a crash, a reboot, a Ctrl-C at the wrong moment -- and
  folders get left behind that were already uploaded, or built but never sent.
  This walks what is on disk and settles each one.

  The check is `rclone check`, not "does a folder with that name exist". Name
  matching would call a half-transferred folder complete and delete the only
  good copy. `check` compares every file's size and hash on both sides and only
  reports success when the remote genuinely has all of it.

  Nothing is deleted that has not been verified first, including after an upload
  -- the upload exiting zero is good evidence, the re-check is proof, and
  deletion cannot be undone.

.EXAMPLE
  .\sync_to_drive.ps1
.EXAMPLE
  .\sync_to_drive.ps1 -WhatIf          # report only, change nothing
.EXAMPLE
  .\sync_to_drive.ps1 -Local "D:\branch-a-artifacts\full\companies" -Remote "gdrive:branch-a/companies"
#>

[CmdletBinding()]
param(
    [string]$Local = "D:\branch-a-artifacts\full\companies",
    [string]$Remote = "gdrive:branch-a/companies",

    # Report what would happen without uploading or deleting anything.
    [switch]$WhatIf,

    # Keep local folders after confirming they are on Drive.
    [switch]$NoDelete,

    # A folder written to more recently than this is assumed to still be under
    # construction and is left alone. Raise it if you see folders skipped that
    # are genuinely finished; lower it only if nothing is building.
    [int]$QuietMinutes = 2
)

# Not 'Stop': rclone writes progress to stderr, which Windows PowerShell turns
# into a terminating error under 'Stop'. Success is read from the exit code.
$ErrorActionPreference = 'Continue'

if (-not (Get-Command rclone -ErrorAction SilentlyContinue)) {
    throw "rclone is not on PATH. Install it with: winget install Rclone.Rclone"
}
if (-not (Test-Path $Local)) {
    Write-Host "Nothing to do - $Local does not exist." -ForegroundColor Yellow
    exit 0
}

Write-Host ""
Write-Host "local : $Local"
Write-Host "remote: $Remote"
if ($WhatIf) { Write-Host "MODE  : report only, nothing will change" -ForegroundColor Yellow }
Write-Host ""

# Each timeframe is handled separately rather than a whole company at a time.
# A company is 10-17 GB and is built one timeframe at a time, so at any given
# moment some of its timeframes are complete and one is half-written. Treating
# the company as a unit would either delete the unfinished one or keep the
# finished ones on disk for no reason.
#
# Found recursively rather than at a fixed depth: the builder writes to
# <company>/tfrecords/timeframe=X, and hard-coding that path meant an empty
# result the moment the layout differed by one level. Searching for the folders
# by name works whatever sits above them.
$folders = Get-ChildItem $Local -Directory -Recurse -Filter "timeframe=*" -ErrorAction SilentlyContinue

if (-not $folders) {
    Write-Host "No dataset folders found." -ForegroundColor Yellow
    exit 0
}

$alreadyThere = 0
$uploaded = 0
$failed = 0
$inProgress = 0
$freedBytes = 0
$uploadedBytes = 0
$uploadSeconds = 0.0
$index = 0
$total = @($folders).Count

function Format-Rate([double]$bytes, [double]$seconds) {
    if ($seconds -le 0) { return "n/a" }
    $mbps = $bytes / 1MB / $seconds
    # Both units, because they answer different questions: MB/s tells you how
    # long the rest will take, Mbps is what your connection is sold as and what
    # you would compare against a speed test.
    return ("{0:N1} MB/s  ({1:N0} Mbps)" -f $mbps, ($mbps * 8))
}

# A folder the builder is still filling looks exactly like a finished one, and
# treating it as finished is the worst outcome available here: it gets uploaded
# while incomplete, verified against the same incomplete local copy (they match,
# because both are missing the same files), deleted locally, and Drive is left
# holding a truncated dataset that every later run reports as done. The loss is
# silent and surfaces weeks later as a training failure.
#
# Two independent signals, because either alone has a blind spot. `.partial`
# files are the builder's own marker for a chunk mid-write, but they exist only
# during the write itself. A recent modification time catches the gap between
# chunks, when no `.partial` exists but the folder is still growing.
function Test-StillBuilding([string]$path, [int]$quietMinutes) {
    if (Get-ChildItem $path -Recurse -File -Filter "*.partial" -ErrorAction SilentlyContinue |
        Select-Object -First 1) {
        return $true
    }
    $newest = Get-ChildItem $path -Recurse -File -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (-not $newest) { return $false }
    return $newest.LastWriteTime -gt (Get-Date).AddMinutes(-$quietMinutes)
}

foreach ($folder in $folders) {
    # The company name is the first folder under $Local on this path, however
    # many levels sit between it and the timeframe folder.
    $relative = $folder.FullName.Substring($Local.TrimEnd('\').Length).TrimStart('\')
    $symbol = ($relative -split '\\')[0]
    $frame = $folder.Name
    $label = "$symbol $frame"
    $destination = "$($Remote.TrimEnd('/'))/$symbol/$frame"

    $sizeBytes = (Get-ChildItem $folder.FullName -Recurse -File |
                  Measure-Object -Property Length -Sum).Sum
    if (-not $sizeBytes) { $sizeBytes = 0 }
    $sizeGB = [math]::Round($sizeBytes / 1GB, 2)

    $index++
    $percent = if ($total) { [int](100 * ($index - 1) / $total) } else { 0 }
    Write-Progress -Activity "Syncing datasets to Drive" `
                   -Status "$index of $total  -  $label" `
                   -PercentComplete $percent

    Write-Host ("[{0,3}/{1}] {2,-28} {3,8} GB  " -f $index, $total, $label, $sizeGB) -NoNewline

    if (Test-StillBuilding $folder.FullName $QuietMinutes) {
        Write-Host "still being written - skipped" -ForegroundColor Yellow
        $inProgress++
        continue
    }

    # --one-way asks only "is everything local also on the remote". Without it,
    # extra files on the remote would count as a mismatch, and the remote is
    # allowed to hold more than this machine has.
    rclone check $folder.FullName $destination --one-way 2>&1 | Out-Null
    $onDrive = ($LASTEXITCODE -eq 0)

    if (-not $onDrive) {
        if ($WhatIf) {
            Write-Host "would UPLOAD" -ForegroundColor Cyan
            continue
        }
        Write-Host "uploading" -ForegroundColor Cyan

        # NOT redirected to Out-Null. --progress draws a live line showing
        # transferred, percentage, speed and ETA, and it writes to the terminal
        # directly -- capturing the stream is what made earlier versions look
        # frozen for twenty minutes on a large folder.
        $clock = [Diagnostics.Stopwatch]::StartNew()
        rclone copy $folder.FullName $destination `
            --transfers 8 --drive-chunk-size 128M --retries 3 `
            --progress --stats 1s
        $clock.Stop()

        if ($LASTEXITCODE -ne 0) {
            Write-Host ("        {0,-28} UPLOAD FAILED" -f $label) -ForegroundColor Red
            $failed++
            continue
        }

        $uploadedBytes += $sizeBytes
        $uploadSeconds += $clock.Elapsed.TotalSeconds
        Write-Host ("        {0,-28} {1}" -f $label,
                    (Format-Rate $sizeBytes $clock.Elapsed.TotalSeconds)) -ForegroundColor DarkGray

        # Re-checked rather than trusted. The next step deletes the only other
        # copy, so "rclone exited zero" is not a good enough reason.
        rclone check $folder.FullName $destination --one-way 2>&1 | Out-Null
        if ($LASTEXITCODE -ne 0) {
            Write-Host ("        {0,-28} uploaded but VERIFY FAILED - kept" -f $label) -ForegroundColor Red
            $failed++
            continue
        }
        $uploaded++
        $status = "uploaded"
    }
    else {
        $alreadyThere++
        $status = "already on Drive"
    }

    if ($NoDelete) {
        Write-Host ("        {0,-28} {1}, kept" -f $label, $status) -ForegroundColor Green
        continue
    }
    if ($WhatIf) {
        Write-Host "$status - would delete locally" -ForegroundColor Green
        continue
    }

    Remove-Item $folder.FullName -Recurse -Force
    $freedBytes += $sizeBytes
    if ($status -eq "already on Drive") {
        Write-Host "$status - deleted locally" -ForegroundColor Green
    } else {
        Write-Host ("        {0,-28} {1} - deleted locally" -f $label, $status) -ForegroundColor Green
    }
}
Write-Progress -Activity "Syncing datasets to Drive" -Completed

# Company folders left empty once their timeframes are gone. Harmless, but they
# make it hard to see at a glance what is actually still on disk.
Get-ChildItem $Local -Directory | Where-Object {
    -not (Get-ChildItem $_.FullName -Recurse -File -ErrorAction SilentlyContinue)
} | ForEach-Object { Remove-Item $_.FullName -Recurse -Force -ErrorAction SilentlyContinue }

Write-Host ""
Write-Host ("already on Drive : {0}" -f $alreadyThere)
Write-Host ("uploaded now     : {0}" -f $uploaded)
if ($inProgress) {
    Write-Host ("still building   : {0}  (run again later)" -f $inProgress) -ForegroundColor Yellow
}
if ($failed) { Write-Host ("failed           : {0}" -f $failed) -ForegroundColor Red }
Write-Host ("disk freed       : {0} GB" -f [math]::Round($freedBytes / 1GB, 2))
if ($uploadedBytes) {
    Write-Host ("uploaded         : {0} GB in {1}" -f `
        [math]::Round($uploadedBytes / 1GB, 2),
        [TimeSpan]::FromSeconds($uploadSeconds).ToString("hh\:mm\:ss"))
    Write-Host ("average speed    : {0}" -f (Format-Rate $uploadedBytes $uploadSeconds))

    # Google allows 750 GB per 24 hours per account, shared across every machine
    # signed in to it. At a typical home uplink the connection is the limit for a
    # single run, but across three machines the quota is what you hit first.
    $hoursFor750 = 750GB / ($uploadedBytes / $uploadSeconds) / 3600
    Write-Host ("Drive 750 GB cap : ~{0:N1} hours of uploading at this rate" -f $hoursFor750) -ForegroundColor DarkGray
}
Write-Host ""
