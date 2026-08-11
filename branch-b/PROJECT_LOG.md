# Branch B (TFT) Deployment — Project Log

Last updated: 2026-08-11

## Credentials / Connection Info

**MySQL (local machine, D:\Coding\... box):**
- Host: `127.0.0.1` (from host) / `host.docker.internal` (from inside container)
- Port: `3306`
- Database: `stock_data`
- User: `root`
- Password: `Madhura@2105`

**MySQL (old 4090 remote setup, no longer primary):**
- Host: `host.docker.internal` (from inside container) — mapped to port `3307`
- Same DB/user/password as above

**4090 machine (Tailscale):**
- Tailscale IP: `100.126.123.88`
- Username: `vit-sys-951`
- Local drive there: `S:\` (branch-a, branch-a-artifacts, branch-b-artifacts, branch-b-data, Code, SISAB)
- Old container there ran image `aryant050/branch-b:latest` (Docker Hub, must stay private per Dockerfile comment)

**Docker Hub:**
- Account: `aryant050`
- Image: `aryant050/branch-b:latest` (pushed from the D:\ machine; pull to 4090 previously failed on DNS — `production.cloudfront.docker.com` unreachable)

## Key Paths

- Repo root: `D:\Coding\Stock Predictor\Stock_Prediction_v1.2.0\branch-b`
- Source: `branch-b\branch_b\*.py` (export_mysql.py, build_shards.py, data.py, train_sharded.py, docker-entrypoint.sh, Dockerfile, etc.)
- Local data volume: `D:\Coding\Stock Predictor\Stock_Prediction_v1.2.0\branch-b\data` → container `/branch-b/data`
- Local artifacts volume: `D:\Coding\Stock Predictor\Stock_Prediction_v1.2.0\branch-b\artifacts` → container `/branch-b/artifacts`
- Parquet export manifest: `data\parquet_stocks\manifest.json`
- Shards output: `artifacts\shards`
- Model checkpoint target: `artifacts\models\tft.ckpt`
- Second connected project folder (not yet used): `D:\Coding\Stock Predictor\Stock-Predictor-v1.1.0\Tick_Data_Harvesting`

## Current Docker Setup (local, D:\ machine)

Image built locally as `branch-b:local` (built from the repo above, includes both fixes below).

Run command used:
```powershell
docker run -d --name branch-b-trainer `
  --gpus all `
  --restart unless-stopped `
  -e BRANCH_B_MYSQL_HOST=host.docker.internal `
  -e BRANCH_B_MYSQL_PORT=3306 `
  -e BRANCH_B_MYSQL_DATABASE=stock_data `
  -e BRANCH_B_MYSQL_USER=root `
  -e BRANCH_B_MYSQL_PASSWORD=Madhura@2105 `
  -v "D:\Coding\Stock Predictor\Stock_Prediction_v1.2.0\branch-b\artifacts:/branch-b/artifacts" `
  -v "D:\Coding\Stock Predictor\Stock_Prediction_v1.2.0\branch-b\data:/branch-b/data" `
  branch-b:local
```

Container currently **stopped** (last `docker stop branch-b-trainer` run while investigating future-dated rows).

## Fixes Applied to the Repo (both confirmed baked into `branch-b:local`)

### 1. `export_mysql.py` — partial-file crash-loop fix
In `export_per_stock()`: if a `.parquet` file exists but its `.report.json` doesn't, the old code's `export()` would raise `FileExistsError` and crash-loop forever. Fixed to detect this partial state, delete the orphaned `.parquet`, and re-export. Confirmed working — full 536-table export completed successfully once (243,494,634 rows, 529 valid stock symbols, 16 tables skipped for schema/no-data reasons).

### 2. `data.py` — `validate()` minute-gap over-strictness fix
The preflight `validate()` used to hard-`raise DataValidationError` on ANY missing minute bar for ANY company (e.g. `360one_minute` — a thinly-traded stock where bars only exist when a trade occurs, so most minutes are legitimately missing). This aborted the entire multi-hour build on data that isn't actually corrupt.
Fixed: gaps are now counted into `minute_gaps_by_company` (returned in the report) instead of raising. Genuine corruption checks (out-of-order timestamps, future dates, bad OHLC) are UNCHANGED and still hard-fail — those are real problems. The per-chunk builder in `build()` already gracefully skips any chunk with a gap (`except DataValidationError: skip`), so this preflight change doesn't weaken real safety, it just stops being stricter than the actual build logic.

## Known Data Issues (unresolved)

### Stale leftover parquet export
`data\parquet_stocks\manifest.json` already existed locally (529 stocks) before we ever ran a fresh export on this machine — origin unknown, likely copied over at some point or left from an earlier test. This caused `[export] manifest.json already exists — skipping export`, so the pipeline was validating OLD/stale data, not this machine's actual current MySQL contents. This is why `abbotindia` future-date errors appeared even though `abbotindia` has no future rows in the current local MySQL scan.

**Next step:** delete `data\parquet_stocks\` contents (or the whole `data` folder) to force a genuine fresh export from this machine's MySQL.

### Future-dated rows in local MySQL (39 / 545 tables)
Ran `check_future_dates.py` against local MySQL (port 3306). Found 39 tables with rows dated `2026-09-01 09:15` through `2026-12-03 15:29` — all in a suspiciously tight, identical range, suggesting leftover test/placeholder data rather than a live pipeline bug. Affected tables (with row counts):

```
ablbl (3487), akzoindia (3295), anthem (3680), arem (749), arem_new (3749),
canhlife (3560), choicein (3121), cpplus (3547), emmvee (3740), enrin (3745),
groww (3750), gujgasltd (750), gvtd (750), gvtd_new (3750), hdbfs (3721),
iciciamc (3750), jainrec (3731), jkbank (743), jkbank_new (3704), jswcement (3728),
lenskart (3741), lgeindia (3750), ltim (749), meesho (3750), mm (750), mm_new (3750),
mmfin (750), mmfin_new (3749), nestleind (3375), neulandlab (3327),
news_features (47, different range: 2017), pinelabs (3663), piramalfin (3683),
pwl (3746), sobha (3189), tatacap (3750), tennind (3718), tmcv (3750), travelfood (2688)
```

Decision made: **delete rows dated after today (2026-08-11) in these 39 tables** (user chose option 1 — "go with 1"). Cleanup script not yet written/run — this is the next action.

Note the `_new`-suffixed duplicate tables (`arem`/`arem_new`, `gvtd`/`gvtd_new`, `jkbank`/`jkbank_new`, `mm`/`mm_new`, `mmfin`/`mmfin_new`) each have a much larger future-row count than their non-`_new` counterpart — same pattern seen earlier with schema-skip duplicates during export. Worth a closer look at what these `_new` tables actually are before assuming they're safe duplicates.

## Diagnostic Scripts Written (in `branch-b\` folder)

- `check_360one_gap.py` — checks `360one_minute` for the specific 2020-04-01 gap (used against the OLD 4090 MySQL on port 3307; superseded)
- `check_future_dates.py` — scans all tables in local MySQL (port 3306) for rows dated after 2026-08-11; this is the one that produced the 39-table list above
- `check_local_db.py` — lists all table names in local MySQL (545 total)

## Immediate Next Steps

1. Write and run a cleanup script: `DELETE FROM <table> WHERE record_date > '2026-08-11 23:59:59'` for each of the 39 tables listed above.
2. Delete/clear `data\parquet_stocks\` so the pipeline does a genuine fresh export from local MySQL.
3. Restart `branch-b-trainer` (`docker start branch-b-trainer` or re-run the full `docker run` command above if the container was removed).
4. Watch `docker logs -f branch-b-trainer` — expect: fresh export (536 tables, will take a while) → categorical vocab scan (~9 min based on prior run) → preflight validate (should now pass cleanly) → shard building → training.
5. Investigate `_new` duplicate tables' purpose before trusting them long-term.
