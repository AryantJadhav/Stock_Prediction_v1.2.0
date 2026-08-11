# Branch A on the RTX 4090. Self-contained - no .env, no run_docker.ps1.
#
#   .\run-4090.ps1 preflight
#   .\run-4090.ps1 train
#   .\run-4090.ps1 logs
#   .\run-4090.ps1 stop
#   .\run-4090.ps1 status

param(
    [Parameter(Position = 0)]
    [ValidateSet('preflight', 'train', 'logs', 'stop', 'status')]
    [string]$Command = 'preflight',

    [string]$Experiment = 'full',
    [string]$Tables = '',
    [string]$ModelsRemote = 'gdrive:branch-a/models',
    [int]$Epochs = 20,
    [int]$BatchSize = 128
)

$image     = 'branch-a:latest'
$artifacts = 'S:\branch-a-artifacts'
$rclone    = "$env:USERPROFILE\.config\rclone"
$name      = 'branch-a-trainer'

New-Item -ItemType Directory -Force -Path $artifacts | Out-Null

$common = @(
    '--gpus', 'all',
    '--shm-size=2g',
    '-v', "${artifacts}:/branch-a/artifacts",
    '-e', 'BRANCH_A_MYSQL_HOST=host.docker.internal',
    '-e', 'BRANCH_A_MYSQL_PORT=3307',
    '-e', 'BRANCH_A_MYSQL_DATABASE=stock_data',
    '-e', 'BRANCH_A_MYSQL_USER=root',
    '-e', 'BRANCH_A_MYSQL_PASSWORD=Madhura@2105',
    '-e', 'TF_CPP_MIN_LOG_LEVEL=1',
    '-w', '/branch-a'
)

# rclone lives on the host, not in the image
if (Test-Path $rclone) {
    $common += @('-v', "${rclone}:/root/.config/rclone")
}

switch ($Command) {

    'preflight' {
        docker run --rm -it @common $image python -m app.preflight
    }

    'train' {
        docker rm -f $name 2>&1 | Out-Null

        $args = @(
            'run', '-d', '--name', $name,
            '--stop-timeout', '3600',
            '--restart', 'unless-stopped'
        ) + $common + @(
            $image, 'python', '-m', 'app.train_all',
            '--experiment', $Experiment,
            '--epochs', "$Epochs",
            '--batch-size', "$BatchSize",
            '--models-remote', $ModelsRemote
        )
        if ($Tables) { $args += @('--tables', $Tables) }

        docker @args
        Write-Host ""
        Write-Host "started. watch it with:  .\run-4090.ps1 logs" -ForegroundColor Green
    }

    'logs'   { docker logs -f $name }

    'stop'   {
        docker stop $name
        Write-Host "stopped after the current company. re-run 'train' to continue." -ForegroundColor Green
    }

    'status' {
        docker ps -a -f "name=^$name$"
        docker run --rm @common $image python -m app.train_all --experiment $Experiment --status
    }
}
