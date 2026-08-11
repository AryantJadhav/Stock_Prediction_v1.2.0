# Setting up the i5 machine as a TFRecord builder

The i5 builds datasets and uploads them to Google Drive. The 4090 machine
downloads them, trains, and deletes them again — so Drive only ever holds the
gap between the two.

This machine needs: Docker, MySQL, rclone, and a copy of the database.

---

## Part A — on the i7, prepare the pendrive

**A1. Check the pendrive is exFAT or NTFS.** FAT32 rejects files over 4 GB and
both the image and the dump exceed that.

```powershell
Get-Volume -DriveLetter E | Select-Object FileSystem, SizeRemaining
```

**A2. Rebuild the image so it contains the current code.**

```powershell
cd "D:\Coding\Stock Predictor\Stock_Prediction_v1.2.0\branch-a"
.\run_docker.ps1 preflight -Rebuild
.\ship_image.ps1 save
```

**A3. Copy the Branch A files.**

```powershell
mkdir E:\branch-a -Force
Copy-Item branch-a-latest.tar, run_docker.ps1, ship_image.ps1, .env.example, `
          DOCKER.md, I5_SETUP.md -Destination E:\branch-a -Force
Copy-Item "$env:APPDATA\rclone\rclone.conf" E:\branch-a -Force
```

**A4. Dump the database.**

A dump, not a copy of the data folder. The i7 runs MySQL 8.0.46 and the i5 will
run 8.0.43 — MySQL upgrades data files forward but never backward, so a raw copy
would simply refuse to start. SQL text has no such restriction.

```powershell
mysqldump -u root -p --databases stock_data --single-transaction --quick `
          --result-file=E:\stock_data.sql
```

`--result-file` rather than `>`, because PowerShell's redirection re-encodes
large text and corrupts it. `--single-transaction` takes a consistent snapshot
without locking the database. `--quick` streams row by row instead of buffering
a whole table into memory.

Expect 25–30 GB. Optional, if you want it smaller:

```powershell
tar.exe -czf E:\stock_data.sql.gz -C E:\ stock_data.sql
Remove-Item E:\stock_data.sql
```

That brings it to roughly 6–8 GB and takes about twenty minutes.

---

## Part B — on the i5, install the prerequisites

**B1. Docker Desktop** — download from docker.com, install, choose the **WSL 2
backend**, then start it and wait for the whale icon to stop animating.

**B2. MySQL 8.0.43.**

```powershell
winget install Oracle.MySQL --version 8.0.43
```

Choose **Server only**. Set a root password and remember it — it does **not**
need to match the i7's. User accounts live in the `mysql` schema, which the dump
does not include, so this machine keeps its own.

**B3. rclone.**

```powershell
winget install Rclone.Rclone
```

Close and reopen PowerShell afterwards so `PATH` refreshes.

---

## Part C — on the i5, restore the database

```powershell
mkdir C:\branch-a
Copy-Item E:\branch-a\* C:\branch-a\ -Force
```

If you compressed the dump:

```powershell
tar.exe -xzf E:\stock_data.sql.gz -C C:\
```

Otherwise copy `E:\stock_data.sql` to `C:\`.

Relax durability before importing. This is the difference between roughly three
hours and roughly six: by default MySQL flushes to disk on every transaction,
which is the right behaviour for a live database and pure overhead for a bulk
restore.

```powershell
mysql -u root -p -e "SET GLOBAL innodb_flush_log_at_trx_commit=2; SET GLOBAL sync_binlog=0;"
```

Then import. Leave it running — it replays every row and rebuilds every index.

```powershell
mysql -u root -p --execute="source C:/stock_data.sql"
```

Afterwards, restore the safe settings and confirm the data arrived:

```powershell
mysql -u root -p -e "SET GLOBAL innodb_flush_log_at_trx_commit=1; SET GLOBAL sync_binlog=1;"
mysql -u root -p -e "SELECT COUNT(*) FROM information_schema.tables WHERE table_schema='stock_data';"
```

That count should be around 544. Then delete `C:\stock_data.sql` to reclaim the
space.

---

## Part D — on the i5, set up Branch A

**D1. Load the Docker image.** Loading rather than rebuilding is deliberate: a
rebuild re-resolves every package from the internet, and "latest compatible"
today is not what it was when this image was built. Two machines that differ in
their cuDNN or numpy can produce models that behave differently for reasons
nobody chose.

```powershell
cd C:\branch-a
.\ship_image.ps1 load -Path branch-a-latest.tar
.\ship_image.ps1 verify
```

**D2. Connect rclone to the same Drive.**

```powershell
mkdir "$env:APPDATA\rclone" -Force
Copy-Item C:\branch-a\rclone.conf "$env:APPDATA\rclone\"
rclone lsd gdrive:
```

That should list your Drive folders.

**D3. Configuration.**

```powershell
mkdir C:\branch-a-artifacts
Copy-Item .env.example .env
notepad .env
```

```
BRANCH_A_MYSQL_HOST=host.docker.internal
BRANCH_A_MYSQL_PORT=3306
BRANCH_A_MYSQL_DATABASE=stock_data
BRANCH_A_MYSQL_USER=root
BRANCH_A_MYSQL_PASSWORD=<the password you set on THIS machine>
ARTIFACTS_DIR=C:\branch-a-artifacts
```

`host.docker.internal` because inside a container `localhost` means the
container, not this PC.

---

## Part E — verify, then start

```powershell
.\run_docker.ps1 preflight -Cpu -Table AXISBANK -Timeframe 15m
```

`-Cpu` because building never uses the GPU, and this avoids a false failure if
Docker Desktop's GPU passthrough is not configured here.

Every line should read `[ ok ]`. If anything fails, the report prints what it
tried and what to change — read the `->` suggestions rather than guessing.

Then check what this machine actually has, which decides `-Jobs`:

```powershell
Get-CimInstance Win32_ComputerSystem | Select-Object @{n='RAM_GB';e={[math]::Round($_.TotalPhysicalMemory/1GB)}}
Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors
```

Each parallel worker holds a company's price history plus the arrays it is
writing — roughly 2 GB. **The ceiling is RAM, not cores.** Eight workers on 16 GB
will swap, which is slower than running sequentially.

| RAM | `-Jobs` |
|---|---|
| 8 GB | 2 |
| 16 GB | 3–4 |
| 32 GB | 6 |

**Start building.** This machine takes the second half of the company list; the
i7 takes the first.

```powershell
.\run_docker.ps1 trainall -Timeframes "3m,5m,15m,45m,1h,1d" -Experiment full -BuildOnly `
  -Upload "gdrive:branch-a/companies" -StartFrom 316 -Jobs 2
```

```powershell
.\run_docker.ps1 logs      # watch
.\run_docker.ps1 status    # progress
.\run_docker.ps1 stopall   # stop; re-run the same command to continue
```

It keeps running when you close the window and resumes by itself after a reboot.
Stopping is safe at any point — on restart it asks Drive what is already there
rather than trusting a local record, so nothing is rebuilt and nothing is missed.

---

## If something goes wrong

**MySQL service will not start after install** — missing Visual C++ runtime:
`winget install Microsoft.VCRedist.2015+.x64`

**`docker: could not select device driver` with `[[gpu]]`** — the NVIDIA
Container Toolkit is not set up. It does not matter for building; use `-Cpu`.

**Preflight says the artifacts mount is `overlay`** — the `-v` mount is missing,
so output would go into the container's own filesystem and vanish when it exits.
Use `run_docker.ps1` rather than a bare `docker run`.

**`CreateFile ...artifacts: The file cannot be accessed by the system`** — the
artifacts path is a symlink Windows cannot follow. Point `ARTIFACTS_DIR` at a
plain folder such as `C:\branch-a-artifacts`.

**Uploads stop with a quota message** — Google Drive allows 750 GB per 24 hours
**per account**, and all three machines share it. Not an error: re-run the same
command tomorrow and it continues from where it stopped.
