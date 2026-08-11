<#
.SYNOPSIS
  Run a Branch A stage in Docker from Windows PowerShell.

.DESCRIPTION
  The PowerShell twin of run_docker.sh. Same stages, same results, so an
  instruction like "build with 15m" means the same thing whether the person
  reading it is on Windows or in WSL.

  Windows differs from Linux in ways that matter here, handled below rather than
  left to be rediscovered:

    * --network host is accepted by Docker Desktop and does not do what it says.
      The container still gets its own network namespace, so a MySQL that
      Windows reaches at 127.0.0.1 is unreachable at that address from inside.
      host.docker.internal is the right answer on Docker Desktop.

    * Paths contain drive letters and spaces. Docker's -v argument is
      colon-separated, and "D:\Coding\Stock Predictor\..." has both. Arguments
      are built as an array and splatted, so PowerShell passes each as one argv
      instead of re-splitting on whitespace.

    * PowerShell flags are -Like -This, not --like --this. Arguments are named
      the PowerShell way here and translated to the Python module's flags.

.EXAMPLE
  .\run_docker.ps1 preflight -Table AXISBANK -Timeframe 15m
.EXAMPLE
  .\run_docker.ps1 build -Tables AXISBANK -Timeframes 15m -Experiment phase1
.EXAMPLE
  .\run_docker.ps1 train -Timeframe 15m -Experiment phase1 -Epochs 20
.EXAMPLE
  # The full per-company cycle, detached: for each company in turn, build its
  # TFRecords, train every timeframe, upload the models to their own folder on
  # Drive, then delete the dataset. Peak disk stays at roughly one company.
  .\run_docker.ps1 trainall -Experiment full -ModelsRemote gdrive:branch-a/models
  .\run_docker.ps1 logs        # watch it
  .\run_docker.ps1 status      # how far along
  .\run_docker.ps1 stopall     # stop after the current company
#>

[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [ValidateSet('preflight', 'build', 'diag', 'train', 'predict', 'test', 'gpu', 'shell',
                 'up', 'down', 'trainall', 'logs', 'status', 'stopall')]
    [string]$Command = 'preflight',

    # Translated to the Python module's flags below. Only pass the ones the
    # stage understands: -Tables is for build, -Timeframe for train, and so on.
    [string]$Table,
    [string]$Tables,
    [string]$Timeframe,
    [string]$Timeframes,
    [string]$Experiment,
    [int]$Epochs,
    [int]$BatchSize,
    [int]$MaxRows,
    # -StartFrom / -Limit split the company list across machines. The two halves
    # never collide because each machine reads its own progress files, and the
    # boundary can be moved later: re-running with a wider range simply skips
    # what is already finished.
    [int]$StartFrom,
    [int]$Limit,

    # Delete each company's TFRecords once its models are trained. Peak disk
    # goes from several TB to ~30 GB. The models are the output; the TFRecords
    # are intermediate and rebuild from MySQL.
    [switch]$Cleanup,

    # Build every company's TFRecords and stop, for splitting the work by stage
    # across two machines. Keeps all datasets on disk, so plan for ~1.8 GB per
    # company at 15m.
    [switch]$BuildOnly,

    # rclone remote to upload each company's dataset to as it is built, e.g.
    # "gdrive:branch-a/companies". The local copy is deleted once the upload is
    # verified, so total disk stays small no matter how much data is produced.
    [string]$Upload,
    [switch]$KeepLocal,

    # rclone remote for TRAINED MODELS, e.g. "gdrive:branch-a/models". Each
    # company gets its own folder under it.
    #
    # This completes the per-company cycle in a single pass:
    #
    #     build TFRecords -> train every timeframe -> upload models -> delete data
    #
    # Distinct from -Upload, which ships the DATASETS for another machine to
    # train from. This ships the RESULTS and reclaims the disk behind them.
    #
    # The delete is gated on the upload being verified with `rclone check`, not
    # merely attempted -- so a Drive quota error costs a retry rather than the
    # models AND the data that would have rebuilt them.
    [string]$ModelsRemote,

    # Companies processed in parallel. 0 auto-detects from core count. The build
    # is single-threaded per company, so this is where the speedup is -- but the
    # ceiling is RAM (~2 GB per worker), not cores.
    [int]$Jobs,

    # rclone remote holding datasets built on the OTHER machine. Each company is
    # downloaded, trained, its models uploaded, and then removed from the remote
    # so the builder has room to continue. The pair to -BuildOnly -Upload.
    [string]$Download,
    [switch]$NoPurge,
    [int]$WaitForData,

    # Consult a remote to decide what is already built, WITHOUT uploading.
    # For when sync_to_drive.ps1 handles the uploading separately.
    [string]$CheckRemote,

    # Cache the parsed dataset so epochs 2..N skip gzip decompression. On a fast
    # GPU that decompression is the bottleneck, not the model. 'memory' needs RAM
    # proportional to the split; 'disk' is bounded and still much faster than
    # re-decompressing every epoch.
    [ValidateSet('off', 'memory', 'disk')]
    [string]$Cache = 'off',
    [double]$CacheLimitGB,

    [switch]$RequireGpu,

    # Bind-mount .\app over the copy baked into the image, so edits on disk take
    # effect without a rebuild. Local convenience only: never on the second PC,
    # where the point is that the image is self-contained.
    [switch]$Dev,

    # Drop --gpus all. For checking wiring on a machine with no NVIDIA GPU.
    # Never for a real training run.
    [switch]$Cpu,

    [switch]$Rebuild,

    # Anything else is forwarded verbatim, so a flag this script has never heard
    # of still reaches the Python module. Use the Python spelling for these:
    #   .\run_docker.ps1 build -Tables AXISBANK '--cost-floor' '0.002'
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Rest
)

# NOT 'Stop'. Windows PowerShell turns every line a native command writes to
# stderr into a terminating error when this is 'Stop' -- and docker writes
# routine output there: `docker image inspect` reports a missing image on
# stderr, `docker build` streams its whole progress log there, and TensorFlow
# logs there too. Under 'Stop' the script dies on ordinary output.
#
# Errors are detected from $LASTEXITCODE instead, which is what a native command
# actually communicates failure with.
$ErrorActionPreference = 'Continue'
Set-Location $PSScriptRoot

$image = if ($env:BRANCH_A_IMAGE) { $env:BRANCH_A_IMAGE } else { 'branch-a:latest' }

# --- .env ------------------------------------------------------------------
# Read as configuration, not executed as script. A .env is a data file; running
# it is how a stray line becomes a command.
$envFile = Join-Path $PSScriptRoot '.env'
if (Test-Path $envFile) {
    foreach ($line in Get-Content $envFile) {
        if ($line -notmatch '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$') { continue }
        $key = $Matches[1]
        $value = $Matches[2].Trim()
        # Strip one layer of quotes, which people add out of habit and which
        # would otherwise become part of the password.
        if ($value -match '^"(.*)"$') { $value = $Matches[1] }
        elseif ($value -match "^'(.*)'$") { $value = $Matches[1] }
        # Anything already set in this shell wins, so a one-off override works.
        if (-not [Environment]::GetEnvironmentVariable($key)) {
            [Environment]::SetEnvironmentVariable($key, $value)
        }
    }
}

# --- checks ----------------------------------------------------------------
if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    throw "docker is not on PATH. Is Docker Desktop installed?"
}

# The CLI stays on PATH when Docker Desktop is stopped, so every command fails
# against a missing named pipe and reports whatever it was asking about rather
# than the actual cause -- "no such image" sends you rebuilding something that
# already exists. One direct question to the daemon avoids that whole detour.
docker info 2>&1 | Out-Null
if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "Docker Desktop is not running." -ForegroundColor Red
    Write-Host "Start it from the Start menu, wait for the whale icon to stop animating,"
    Write-Host "then run this again."
    exit 1
}

# -Download trains from datasets built elsewhere. Company metadata is already
# inside those TFRecords, so that machine never queries MySQL and must not be
# required to have it configured.
if ($Command -notin @('shell', 'test', 'gpu') -and -not $Download) {
    $missing = @('BRANCH_A_MYSQL_HOST', 'BRANCH_A_MYSQL_DATABASE',
                 'BRANCH_A_MYSQL_USER', 'BRANCH_A_MYSQL_PASSWORD') |
        Where-Object { -not [Environment]::GetEnvironmentVariable($_) }
    if ($missing) {
        Write-Host "Missing setting(s): $($missing -join ', ')" -ForegroundColor Red
        Write-Host ""
        Write-Host "Create your .env file first:"
        Write-Host "  Copy-Item .env.example .env"
        Write-Host "  notepad .env"
        exit 1
    }
}

# --- artifacts -------------------------------------------------------------
# This folder is what makes results appear on your PC. Without it, everything a
# run produces lives inside the container and is deleted when it exits -- the run
# reports success and leaves nothing behind.
$artifacts = if ($env:ARTIFACTS_DIR) { $env:ARTIFACTS_DIR } else { Join-Path $PSScriptRoot 'artifacts' }

# A symlink created inside WSL is stored as a reparse point Windows cannot
# interpret: Get-Item reports it with an empty LinkType and Target, and Docker
# Desktop refuses it with "The file cannot be accessed by the system" -- an
# error that says nothing about symlinks and sends you looking at permissions.
#
# run_phase1.sh actively suggests making that symlink, because a native Linux
# path is much faster for a dataset build under WSL. So this is a trap the
# project sets for itself, and it is worth naming precisely.
$existing = Get-Item -LiteralPath $artifacts -Force -ErrorAction SilentlyContinue
if ($existing -and ($existing.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
    Write-Host ""
    Write-Host "The artifacts path is a symlink Windows cannot follow:" -ForegroundColor Red
    Write-Host "  $artifacts"
    Write-Host ""
    Write-Host "It was almost certainly created from WSL. Docker Desktop runs on the"
    Write-Host "Windows side and cannot resolve it, so the mount fails."
    Write-Host ""
    Write-Host "Point somewhere real instead:" -ForegroundColor Cyan
    Write-Host '  mkdir D:\branch-a-artifacts'
    Write-Host '  $env:ARTIFACTS_DIR = "D:\branch-a-artifacts"'
    Write-Host ""
    Write-Host "or set ARTIFACTS_DIR in .env to make it permanent."
    Write-Host ""
    Write-Host "Anything the symlink points at still exists inside WSL. To find it:"
    Write-Host "  wsl readlink '$($artifacts -replace '\\', '/')'"
    exit 1
}

New-Item -ItemType Directory -Force -Path $artifacts | Out-Null
$artifacts = (Resolve-Path $artifacts).Path

# --- build -----------------------------------------------------------------
# `docker images -q` rather than `docker image inspect`: inspect reports a
# missing image by writing to stderr and exiting non-zero, and "the image is not
# there yet" is the normal first-run case, not a failure. `images -q` answers the
# same question by printing an ID or nothing, exits 0 either way, and writes
# nothing to stderr -- so there is no error for PowerShell to trip over.
$imageId = docker images -q $image | Select-Object -First 1
$imageExists = -not [string]::IsNullOrWhiteSpace($imageId)

if ($Rebuild -or -not $imageExists) {
    if ($Rebuild) { Write-Host "rebuilding $image ..." -ForegroundColor Cyan }
    else { Write-Host "image $image not found - building it (first run takes ~10 min)" -ForegroundColor Cyan }
    docker build -t $image $PSScriptRoot
    if ($LASTEXITCODE -ne 0) { throw "docker build failed" }
}

# --- up / down -------------------------------------------------------------
# A long-lived container you drive from Docker Desktop's Exec tab.
#
# The reason this exists: Docker Desktop's own Run dialog cannot pass --gpus all.
# A container started from the GUI therefore has no GPU, trains on CPU, and
# gives no indication that anything is wrong. Starting it here once, with the
# GPU and the mounts already correct, means the GUI is only ever used to type
# commands into a container that is already set up properly.
$containerName = 'branch-a'
$trainerName = 'branch-a-train'

# rclone's config lives on the host, outside the image, for the same reason .env
# does: it holds a credential. Mounted read-only at the path rclone looks in.
$rcloneConf = Join-Path $env:APPDATA 'rclone\rclone.conf'
$rcloneMount = @()
if (Test-Path $rcloneConf) {
    $rcloneMount = @('-v', "${rcloneConf}:/root/.config/rclone/rclone.conf:ro")
}

# --- the long run ----------------------------------------------------------
# Detached and named, not foreground, because this job outlives the window you
# start it from. A `docker run -it` dies the moment PowerShell closes, the
# laptop sleeps, or the SSH session drops -- and losing a two-day run to a closed
# window is the kind of mistake that only has to happen once.
if ($Command -eq 'trainall') {
    $running = docker ps -q -f "name=^$trainerName$" | Select-Object -First 1
    if ($running) {
        Write-Host "training is already running." -ForegroundColor Yellow
        Write-Host "  watch it:   .\run_docker.ps1 logs"
        Write-Host "  progress:   .\run_docker.ps1 status"
        Write-Host "  stop it:    .\run_docker.ps1 stopall"
        exit 0
    }
    docker rm -f $trainerName 2>&1 | Out-Null

    $trainArgs = @(
        'run', '-d', '--name', $trainerName,
        '--shm-size=2g',
        # Docker sends SIGTERM, waits TEN SECONDS, then SIGKILLs. train_all's
        # handler deliberately finishes the company in progress before exiting,
        # which takes minutes -- so the default guarantees a hard kill partway
        # through a write, every single time. Observed as `Exited (137)` right
        # after "interrupt received": the graceful shutdown never gets to run.
        #
        # An hour is far longer than any single company needs and costs nothing
        # when the process exits sooner.
        '--stop-timeout', '3600',
        # Auto-restart means a Windows reboot or a Docker Desktop update resumes
        # the run by itself. Safe precisely because train_all re-reads what is
        # finished on disk at startup: a restart costs seconds, not progress.
        '--restart', 'unless-stopped',
        '-v', "${artifacts}:/branch-a/artifacts",
        '-e', 'BRANCH_A_MYSQL_HOST', '-e', 'BRANCH_A_MYSQL_PORT',
        '-e', 'BRANCH_A_MYSQL_DATABASE', '-e', 'BRANCH_A_MYSQL_USER',
        '-e', 'BRANCH_A_MYSQL_PASSWORD',
        '-e', 'TF_CPP_MIN_LOG_LEVEL=1',
        '-w', '/branch-a'
    )
    if (-not $Cpu) { $trainArgs += @('--gpus', 'all') }
    if ($Dev) { $trainArgs += @('-v', "$PSScriptRoot\app:/branch-a/app") }
    # -ModelsRemote belongs in this list for the same reason the others do: it
    # talks to Drive from inside the container, and the container has rclone but
    # not YOUR rclone config. Leaving it out would let the run start, train a
    # company for half an hour, and only then fail on "didn't find section in
    # config file" -- with --restart unless-stopped turning that into a loop.
    if ($Upload -or $Download -or $CheckRemote -or $ModelsRemote) {
        if (-not $rcloneMount) {
            Write-Host "-Upload / -ModelsRemote needs rclone configured on this PC." -ForegroundColor Red
            Write-Host "Expected config at: $rcloneConf"
            Write-Host "Run 'rclone config' first, or copy rclone.conf from the other machine."
            exit 1
        }
        $trainArgs += $rcloneMount
    }
    $trainArgs += @($image, 'python', '-m', 'app.train_all')

    if ($Tables)     { $trainArgs += @('--tables', $Tables) }
    if ($Timeframes) { $trainArgs += @('--timeframes', $Timeframes) }
    if ($Experiment) { $trainArgs += @('--experiment', $Experiment) }
    if ($Epochs)     { $trainArgs += @('--epochs', "$Epochs") }
    if ($BatchSize)  { $trainArgs += @('--batch-size', "$BatchSize") }
    if ($MaxRows)    { $trainArgs += @('--max-rows', "$MaxRows") }
    if ($StartFrom)  { $trainArgs += @('--start-from', "$StartFrom") }
    if ($Limit)      { $trainArgs += @('--limit', "$Limit") }
    if ($Cleanup)    { $trainArgs += '--cleanup' }
    if ($BuildOnly)  { $trainArgs += '--build-only' }
    if ($Upload)     { $trainArgs += @('--upload', $Upload) }
    if ($ModelsRemote) { $trainArgs += @('--models-remote', $ModelsRemote) }
    if ($KeepLocal)  { $trainArgs += '--keep-local' }
    if ($Jobs)        { $trainArgs += @('--jobs', "$Jobs") }
    if ($Download)     { $trainArgs += @('--download', $Download) }
    if ($NoPurge)      { $trainArgs += '--no-purge' }
    if ($WaitForData)  { $trainArgs += @('--wait-for-data', "$WaitForData") }
    if ($CheckRemote)  { $trainArgs += @('--check-remote', $CheckRemote) }
    if ($Cache -ne 'off') { $trainArgs += @('--cache', $Cache) }
    if ($CacheLimitGB) { $trainArgs += @('--cache-limit-gb', "$CacheLimitGB") }
    if ($Rest)       { $trainArgs += $Rest }

    # Dry-run the EXACT arguments before launching detached with a restart policy.
    #
    # An earlier version only checked that the module imported. That missed the
    # case that actually happened: the module was present but a newly added flag
    # was not, because source is baked into the image and the image predated the
    # flag. The container then died on argparse in a fraction of a second,
    # --restart unless-stopped revived it, and the result was an invisible crash
    # loop -- `docker ps` showing a healthy container, a log repeating one line,
    # and no training at all.
    #
    # Checking the import proved the wrong thing. Passing the real arguments with
    # --status appended proves the right one: argparse sees exactly what the
    # detached run will see, and --status exits immediately without doing work.
    $probe = @('run', '--rm',
               '-v', "${artifacts}:/branch-a/artifacts",
               '-e', 'BRANCH_A_MYSQL_HOST', '-e', 'BRANCH_A_MYSQL_PORT',
               '-e', 'BRANCH_A_MYSQL_DATABASE', '-e', 'BRANCH_A_MYSQL_USER',
               '-e', 'BRANCH_A_MYSQL_PASSWORD', '-w', '/branch-a')
    # Everything from the image name onwards, plus --status.
    $probe += $trainArgs[($trainArgs.IndexOf($image))..($trainArgs.Count - 1)]
    $probe += '--status'

    $probeOutput = & docker @probe 2>&1
    if ($LASTEXITCODE -ne 0) {
        Write-Host ""
        Write-Host "The image cannot run this command:" -ForegroundColor Red
        $probeOutput | ForEach-Object { Write-Host "  $_" }
        Write-Host ""
        Write-Host "Source is baked into the image, so code or flags added since the"
        Write-Host "last build are not in it. Rebuild:"
        Write-Host "  .\run_docker.ps1 preflight -Rebuild" -ForegroundColor Cyan
        Write-Host ""
        Write-Host "While editing code, -Dev mounts .\app over the baked copy and"
        Write-Host "skips rebuilds entirely."
        exit 1
    }
    $probeOutput | ForEach-Object { Write-Host "  $_" -ForegroundColor DarkGray }

    & docker @trainArgs | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "could not start training" }

    Write-Host ""
    Write-Host "Training started in the background." -ForegroundColor Green
    Write-Host "  artifacts -> $artifacts"
    Write-Host ""
    Write-Host "It keeps running when you close this window, and resumes by itself"
    Write-Host "after a reboot. Nothing is lost if the PC shuts down."
    Write-Host ""
    Write-Host "  watch live:  .\run_docker.ps1 logs" -ForegroundColor Cyan
    Write-Host "  progress:    .\run_docker.ps1 status" -ForegroundColor Cyan
    Write-Host "  stop:        .\run_docker.ps1 stopall" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "Full log also written to: $artifacts\<experiment>\train-all.log"
    exit 0
}

if ($Command -eq 'logs') {
    Write-Host "following $trainerName - Ctrl-C stops watching, NOT the training" -ForegroundColor DarkGray
    docker logs -f --tail 100 $trainerName
    exit 0
}

if ($Command -eq 'stopall') {
    # `rm -f` rather than `stop`, because --restart unless-stopped would bring a
    # merely-stopped container back on the next Docker Desktop start.
    docker rm -f $trainerName 2>&1 | Out-Null
    Write-Host "training stopped. Re-run 'trainall' to continue where it left off." -ForegroundColor Cyan
    exit 0
}

if ($Command -eq 'status') {
    # A separate throwaway container, so asking for progress can never disturb
    # the job that is running.
    $statusArgs = @(
        'run', '--rm',
        '-v', "${artifacts}:/branch-a/artifacts",
        '-e', 'BRANCH_A_MYSQL_HOST', '-e', 'BRANCH_A_MYSQL_PORT',
        '-e', 'BRANCH_A_MYSQL_DATABASE', '-e', 'BRANCH_A_MYSQL_USER',
        '-e', 'BRANCH_A_MYSQL_PASSWORD',
        '-w', '/branch-a', $image,
        'python', '-m', 'app.train_all', '--status'
    )
    if ($Tables)     { $statusArgs += @('--tables', $Tables) }
    if ($Timeframes) { $statusArgs += @('--timeframes', $Timeframes) }
    if ($Experiment) { $statusArgs += @('--experiment', $Experiment) }
    if ($Epochs)     { $statusArgs += @('--epochs', "$Epochs") }
    & docker @statusArgs
    exit $LASTEXITCODE
}

if ($Command -eq 'down') {
    docker rm -f $containerName 2>&1 | Out-Null
    Write-Host "stopped and removed container '$containerName'" -ForegroundColor Cyan
    exit 0
}

if ($Command -eq 'up') {
    # Replace rather than reuse. A container left running from an earlier session
    # holds the OLD image and the OLD environment, so `up` after a rebuild would
    # silently keep running yesterday's code.
    docker rm -f $containerName 2>&1 | Out-Null

    $upArgs = @(
        'run', '-d', '--name', $containerName,
        '--shm-size=2g',
        '-v', "${artifacts}:/branch-a/artifacts",
        '-e', 'BRANCH_A_MYSQL_HOST', '-e', 'BRANCH_A_MYSQL_PORT',
        '-e', 'BRANCH_A_MYSQL_DATABASE', '-e', 'BRANCH_A_MYSQL_USER',
        '-e', 'BRANCH_A_MYSQL_PASSWORD',
        '-e', 'TF_CPP_MIN_LOG_LEVEL=1',
        '-w', '/branch-a'
    )
    if (-not $Cpu) { $upArgs += @('--gpus', 'all') }
    if ($Dev) {
        $upArgs += @('-v', "$PSScriptRoot\app:/branch-a/app")
        $upArgs += @('-v', "$PSScriptRoot\tests:/branch-a/tests")
    }
    # `sleep infinity` keeps the container alive with nothing running in it, so
    # it costs nothing while idle and every command you type starts instantly --
    # no container startup, and TensorFlow's import cost paid per command rather
    # than per run.
    $upArgs += @($image, 'sleep', 'infinity')

    & docker @upArgs | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "could not start container" }

    Write-Host ""
    Write-Host "Container '$containerName' is running." -ForegroundColor Green
    Write-Host "  artifacts -> $artifacts"
    Write-Host ""
    Write-Host "In Docker Desktop: Containers -> $containerName -> Exec" -ForegroundColor Cyan
    Write-Host "Then type any of:"
    Write-Host "  python -m app.preflight --table AXISBANK --timeframe 15m"
    Write-Host "  python -m pytest tests/ -q"
    Write-Host "  python -m app.phase1_tfrecord_builder --tables AXISBANK --timeframes 15m --experiment phase1"
    Write-Host "  python -m app.phase1_diagnostics --timeframes 15m --experiment phase1"
    Write-Host "  python -m app.phase1_training --timeframe 15m --experiment phase1 --epochs 20"
    Write-Host ""
    Write-Host "Stop it with:  .\run_docker.ps1 down"
    exit 0
}

# --- run -------------------------------------------------------------------
$dockerArgs = @(
    'run', '--rm', '-it',
    '--shm-size=2g',
    '-v', "${artifacts}:/branch-a/artifacts",
    '-e', 'BRANCH_A_MYSQL_HOST', '-e', 'BRANCH_A_MYSQL_PORT',
    '-e', 'BRANCH_A_MYSQL_DATABASE', '-e', 'BRANCH_A_MYSQL_USER',
    '-e', 'BRANCH_A_MYSQL_PASSWORD',
    '-e', 'TF_CPP_MIN_LOG_LEVEL=1',
    '-w', '/branch-a'
)

if (-not $Cpu) { $dockerArgs += @('--gpus', 'all') }

if ($Dev) {
    # Only .\app and .\tests, not the whole folder: mounting all of /branch-a
    # would cover /branch-a/artifacts too and undo the artifacts mount.
    $dockerArgs += @('-v', "$PSScriptRoot\app:/branch-a/app")
    $dockerArgs += @('-v', "$PSScriptRoot\tests:/branch-a/tests")
}

$dockerArgs += $image

$module = switch ($Command) {
    'preflight' { @('python', '-m', 'app.preflight') }
    'build'     { @('python', '-m', 'app.phase1_tfrecord_builder') }
    'diag'      { @('python', '-m', 'app.phase1_diagnostics') }
    'train'     { @('python', '-m', 'app.phase1_training') }
    'predict'   { @('python', '-m', 'app.phase1_predict') }
    'test'      { @('python', '-m', 'pytest', 'tests/', '-q') }
    'gpu'       { @('python', '-c', "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))") }
    'shell'     { @('bash') }
}
$dockerArgs += $module

# PowerShell-style parameters translated to the module's own flags. Doing it
# here rather than making the caller type --table means PowerShell can validate
# and tab-complete them, and a typo fails immediately instead of reaching Python
# and dying several seconds into container startup.
if ($Table)      { $dockerArgs += @('--table', $Table) }
if ($Tables)     { $dockerArgs += @('--tables', $Tables) }
if ($Timeframe)  { $dockerArgs += @('--timeframe', $Timeframe) }
if ($Timeframes) { $dockerArgs += @('--timeframes', $Timeframes) }
if ($Experiment) { $dockerArgs += @('--experiment', $Experiment) }
if ($Epochs)     { $dockerArgs += @('--epochs', "$Epochs") }
if ($BatchSize)  { $dockerArgs += @('--batch-size', "$BatchSize") }
if ($MaxRows)    { $dockerArgs += @('--max-rows', "$MaxRows") }
if ($RequireGpu) { $dockerArgs += '--require-gpu' }
if ($Rest)       { $dockerArgs += $Rest }

Write-Host "artifacts -> $artifacts" -ForegroundColor DarkGray
& docker @dockerArgs
exit $LASTEXITCODE
