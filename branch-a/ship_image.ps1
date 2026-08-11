<#
.SYNOPSIS
  Move the Branch A Docker image to another PC, from Windows PowerShell.

.DESCRIPTION
  The PowerShell twin of ship_image.sh, for machines where Docker Desktop is
  driven from Windows rather than from inside WSL.

  Why copy the image at all, rather than rebuilding on the other PC? A rebuild
  re-resolves every package from the internet, and "latest compatible" today is
  not what it was when this image was built. The two machines would then differ
  in ways nobody chose and nobody can see -- a different cuDNN, a different numpy
  -- and a model that trains correctly on one can behave differently on the
  other. Copying the image makes them byte-identical, which is the entire point
  of containerising this in the first place.

  Note on compression: PowerShell's pipeline converts objects to text, which
  corrupts binary data. So `docker save` writes to a file with -o, and
  compression is done afterwards with .NET streams rather than by piping.

.EXAMPLE
  .\ship_image.ps1 save
.EXAMPLE
  .\ship_image.ps1 save -Compress
.EXAMPLE
  .\ship_image.ps1 load -Path D:\branch-a-latest.tar.gz
.EXAMPLE
  .\ship_image.ps1 verify
#>

[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [ValidateSet('save', 'load', 'verify', 'push', 'pull')]
    [string]$Command = 'save',

    # File to write (save) or read (load). Defaults to a name beside this script.
    [string]$Path,

    # Registry name for push/pull, e.g. gauri/branch-a:1.0
    [string]$Target,

    # Gzip the archive. Roughly halves the size, takes several minutes, and
    # needs room for both files at once while it runs.
    [switch]$Compress
)

# Not 'Stop': docker writes routine progress to stderr, which Windows PowerShell
# turns into terminating errors under 'Stop'. Failure is detected via
# $LASTEXITCODE, which is how a native command actually reports it.
$ErrorActionPreference = 'Continue'
Set-Location $PSScriptRoot

$image = if ($env:BRANCH_A_IMAGE) { $env:BRANCH_A_IMAGE } else { 'branch-a:latest' }

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    throw "docker is not on PATH. Is Docker Desktop installed?"
}

# The docker CLI stays on PATH when Docker Desktop is not running, and every
# command then fails against the missing named pipe. Left unchecked, that
# surfaces as whatever the next command happened to be asking -- "no local
# image, build it first" -- which sends you off rebuilding an image that is
# sitting there perfectly fine. Ask the daemon directly instead.
docker info 2>&1 | Out-Null
if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "Docker Desktop is not running." -ForegroundColor Red
    Write-Host "Start it from the Start menu and wait for the whale icon to stop animating,"
    Write-Host "then run this again. Your image is still there."
    exit 1
}

function Get-ImageId {
    $id = docker images -q $image | Select-Object -First 1
    if ([string]::IsNullOrWhiteSpace($id)) { return $null }
    return $id
}

function Compress-File([string]$source, [string]$destination) {
    Write-Host "compressing (several minutes) ..." -ForegroundColor DarkGray
    $in = [IO.File]::OpenRead($source)
    $out = [IO.File]::Create($destination)
    $gzip = New-Object IO.Compression.GZipStream($out, [IO.Compression.CompressionLevel]::Fastest)
    try { $in.CopyTo($gzip, 1MB) }
    finally { $gzip.Dispose(); $out.Dispose(); $in.Dispose() }
}

function Expand-File([string]$source, [string]$destination) {
    Write-Host "decompressing ..." -ForegroundColor DarkGray
    $in = [IO.File]::OpenRead($source)
    $gzip = New-Object IO.Compression.GZipStream($in, [IO.Compression.CompressionMode]::Decompress)
    $out = [IO.File]::Create($destination)
    try { $gzip.CopyTo($out, 1MB) }
    finally { $out.Dispose(); $gzip.Dispose(); $in.Dispose() }
}

switch ($Command) {

'save' {
    if (-not (Get-ImageId)) {
        throw "no local image $image. Build it first:  .\run_docker.ps1 preflight"
    }
    $bytes = [int64](docker image inspect $image --format '{{.Size}}')
    Write-Host "image $image is $([math]::Round($bytes / 1GB, 1)) GB uncompressed" -ForegroundColor Cyan

    $tar = if ($Path) { $Path -replace '\.gz$', '' } else { Join-Path $PSScriptRoot 'branch-a-latest.tar' }
    Write-Host "exporting -> $tar"
    Write-Host "this takes a few minutes and shows no progress; let it finish" -ForegroundColor DarkGray

    docker save -o $tar $image
    if ($LASTEXITCODE -ne 0) { throw "docker save failed" }

    $final = $tar
    if ($Compress) {
        $final = "$tar.gz"
        Compress-File $tar $final
        # Removed only after the compressed file exists, so a failure part way
        # through cannot leave you with neither.
        Remove-Item $tar -Force
    }

    $size = [math]::Round((Get-Item $final).Length / 1GB, 2)
    Write-Host ""
    Write-Host "wrote $final ($size GB)" -ForegroundColor Green
    Write-Host ""
    Write-Host "Copy to the other PC, along with these small files:"
    Write-Host "  run_docker.ps1   ship_image.ps1   .env.example   DOCKER.md"
    Write-Host ""
    Write-Host "Then there:"
    Write-Host "  .\ship_image.ps1 load -Path $(Split-Path $final -Leaf)"
}

'load' {
    if (-not $Path) { $Path = Join-Path $PSScriptRoot 'branch-a-latest.tar' }
    if (-not (Test-Path $Path)) { throw "file not found: $Path" }

    $tar = $Path
    $temporary = $null
    if ($Path -like '*.gz') {
        $temporary = $Path -replace '\.gz$', ''
        Expand-File $Path $temporary
        $tar = $temporary
    }

    Write-Host "importing $tar ..."
    docker load -i $tar
    $failed = ($LASTEXITCODE -ne 0)
    if ($temporary) { Remove-Item $temporary -Force -ErrorAction SilentlyContinue }
    if ($failed) { throw "docker load failed" }

    Write-Host ""
    Write-Host "Loaded. Next on this machine:" -ForegroundColor Green
    Write-Host "  Copy-Item .env.example .env"
    Write-Host "  notepad .env               # MySQL address and ARTIFACTS_DIR for THIS PC"
    Write-Host "  .\run_docker.ps1 preflight -Table AXISBANK -Timeframe 15m"
}

'verify' {
    if (-not (Get-ImageId)) { throw "no local image $image" }
    Write-Host "image:  $image"
    docker image inspect $image --format 'id:     {{.Id}}
built:  {{.Created}}
size:   {{.Size}} bytes'

    # Import-only, with no GPU and no database. This separates "did the image
    # arrive intact" from "is this machine wired up" -- two questions that
    # produce very similar-looking failures if asked together.
    Write-Host ""
    Write-Host "-- modules import --" -ForegroundColor Cyan
    docker run --rm $image python -c @"
import importlib
for name in ['app.tactical_features', 'app.tfrecord_builder',
             'app.phase1_tfrecord_builder', 'app.phase1_training',
             'app.phase1_predict', 'app.preflight']:
    importlib.import_module(name); print('  ok', name)
"@
    if ($LASTEXITCODE -ne 0) { throw "the image is damaged - copy it again" }

    Write-Host ""
    Write-Host "-- cuDNN --" -ForegroundColor Cyan
    docker run --rm $image python -c @"
import ctypes
print('  cuDNN runtime version:', ctypes.CDLL('libcudnn.so.9').cudnnGetVersion())
"@

    Write-Host ""
    Write-Host "Image is sound. Now check the machine:" -ForegroundColor Green
    Write-Host "  .\run_docker.ps1 preflight -Table AXISBANK -Timeframe 15m"
}

'push' {
    if (-not $Target) { throw "usage: .\ship_image.ps1 push -Target user/repo:tag" }
    # Tagged rather than renamed, so the local branch-a:latest stays valid and
    # the other scripts keep working without learning the registry name.
    docker tag $image $Target
    docker push $Target
    if ($LASTEXITCODE -ne 0) { throw "docker push failed" }
    Write-Host ""
    Write-Host "On the other PC:  .\ship_image.ps1 pull -Target $Target" -ForegroundColor Green
}

'pull' {
    if (-not $Target) { throw "usage: .\ship_image.ps1 pull -Target user/repo:tag" }
    docker pull $Target
    if ($LASTEXITCODE -ne 0) { throw "docker pull failed" }
    docker tag $Target $image
    Write-Host ""
    Write-Host "tagged as $image" -ForegroundColor Green
    Write-Host "Next:  .\run_docker.ps1 preflight -Table AXISBANK -Timeframe 15m"
}

}
