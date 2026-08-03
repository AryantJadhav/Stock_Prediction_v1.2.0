# Sync local codebase to target server
$RemoteHost = "100.78.76.96"
$RemoteUser = "aryant"
$RemoteDir = "/home/aryant/Stock_Prediction_v1.2.0"

Write-Host "Creating remote target directory $RemoteDir on $RemoteHost..."
ssh "$RemoteUser@$RemoteHost" "mkdir -p $RemoteDir"

$TempArchive = "codebase_sync_$([DateTime]::Now.Ticks).tar.gz"
Write-Host "Creating archive $TempArchive..."
tar --exclude='.git' --exclude='node_modules' --exclude='target' --exclude='.venv*' --exclude='.idea' --exclude='.vscode' --exclude='*.tar.gz' --exclude='artifacts' -czf $TempArchive -C "d:\Coding\Stock Predictor\Stock_Prediction_v1.2.0" .

Write-Host "Copying to $RemoteHost..."
scp $TempArchive "${RemoteUser}@${RemoteHost}:${RemoteDir}/${TempArchive}"

Write-Host "Extracting on $RemoteHost..."
ssh "$RemoteUser@$RemoteHost" "cd $RemoteDir && tar -xzf $TempArchive && rm -f $TempArchive"

Remove-Item $TempArchive -ErrorAction SilentlyContinue
Write-Host "Sync complete!"

