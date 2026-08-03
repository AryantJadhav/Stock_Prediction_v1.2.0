# Branch B — Strategic TFT

The target is minute `close`; model loss is pinball loss for quantiles 0.1,
0.5, and 0.9. PyTorch Forecasting's `TemporalFusionTransformer` is used so
the model retains TFT variable selection, GRN/GLU gating, static contexts,
LSTM sequence processing, and interpretable attention.

Each model series is `(company_id, trading date)`. This intentionally prevents
an encoder or forecast horizon crossing an NSE session close. The canonical Parquet
must be strictly ordered by `company_id, date`; the streaming preflight aborts on
out-of-order, missing, or duplicate minute bars.

`data.py` reads the canonical Parquet through `pyarrow.dataset` scanners. It
never loads the full source into pandas: `read_period` has a mandatory row cap.
Use adjacent bounded date jobs to cover the large corpus. `validate(as_of)` is
a full streaming preflight check and fails on future-dated rows or invalid
OHLCV values. It also reports static-field null rates per company.

`DataConfig.session_close_minute` defaults to `15:29` (935 minutes since
midnight). Set `allow_minutes_after_close=1` on `DataConfig` to accept a
closing-auction bar at `15:30` without raising; the default `0` preserves the
original strict behaviour. When a late bar is accepted its `minutes_to_close`
feature value will be negative (e.g. `-1` for a 15:30 bar) — this is
intentional; the model sees it as a real-valued feature, not a filtered-out row.

Default windowing is 240 encoder minutes and 60 forecast minutes. This gives
four hours of same-session context and one-hour strategic forecast while
limiting GPU attention cost. Both values are CLI options.

```powershell
python -m pip install -r requirements.txt
python -m branch_b.train --data "D:\path\branch_b_canonical_dataset.parquet" --as-of 2026-07-29 --train-start 2024-01-01 --train-end 2024-02-01 --val-start 2024-02-01 --val-end 2024-02-08 --output-dir artifacts\run_01
```

`train` has MLflow logging, early stopping, checkpoints, mixed precision and
gradient accumulation. `tune` invokes PyTorch Forecasting's Optuna TFT
integration for hidden size, attention-head count, dropout, and learning rate.
`evaluate` writes median MAE/RMSE, 80% coverage/calibration, a carry-forward
persistence baseline (`naive_mae`, `naive_rmse`), and `interpret_output()`
variable/attention artifacts.

## MySQL export

Branch B exports from the read-only stock_data account used by Branch A. Each selected per-symbol table must contain date, open, high, low, close, and volume.

Set BRANCH_B_MYSQL_HOST, BRANCH_B_MYSQL_DATABASE, BRANCH_B_MYSQL_USER, and BRANCH_B_MYSQL_PASSWORD, then run:

python -m branch_b.export_mysql --tables RELIANCE,TRIVENI --output data/branch_b_canonical_dataset.parquet

The exporter uses SELECT only, writes chunks to Parquet, and refuses to overwrite an existing output. It temporarily assigns NSE/Unknown metadata when MySQL has no company metadata fields.


Per-stock export for all valid MySQL tables:

python -m branch_b.export_mysql --per-stock-dir data/parquet_stocks

This creates one <table>.parquet file per stock and data/parquet_stocks/manifest.json. The target directory must not already contain files.

## Pipeline (one command, all stages)

`pipeline.py` runs build -> train -> evaluate from a single JSON config, so the
same paths and covariate files are guaranteed to reach every stage. Passing a VIX
file to training but not evaluation (easy to do by hand) silently makes the metrics
meaningless -- the config removes that class of mistake.

python -m branch_b.pipeline --init pipeline.json      # write a starter config, then edit it
python -m branch_b.pipeline --config pipeline.json    # run everything

Re-running after an interruption is safe and is the intended way to resume: the
pipeline skips stages already marked complete in `pipeline-state.json`, and each
stage resumes *within* itself (builder via `build-state.json`, trainer per-shard via
`progress.json`). Use `--stages train` to run one stage, `--force` to redo a
completed one.

Note `eval_start`/`eval_end` in the config: `evaluate.py` has no sharding and loads
its window into one frame, so keep it to weeks/months inside the test split (the
last 15% of `start`..`end`) rather than the whole training range.

## Training in parts (large date ranges / all symbols)

`train.py` loads its whole training window into memory at once, which caps it well
below the full 529-symbol corpus (~243M rows). For the full corpus use the
two-stage build-then-train pattern, which mirrors Branch A's
`resumable_contextual_tfrecord_builder.py` + `resumable_contextual_training_v2.py`.

**Stage 1 -- build shards** (once per dataset/config):

python -m branch_b.build_shards --data ..\data\parquet_stocks --as-of 2026-08-02 --start 2020-01-01 --end 2026-06-30 --chunk-months 3 --macro-vix-csv ..\data\macro\VIX.csv --events-dir ..\data\events --rbi-calendar-csv ..\data\rbi_mpc_dates.csv --output artifacts\shards

Writes `split=train|validation|test` Parquet shards (chronological 70/15/15, same
ratios as Branch A's `split_for_index`). All feature work -- regime SMAs, session
grouping, VIX/RBI/GDELT joins -- happens here once instead of every epoch.
Restart-safe: `build-state.json` records a `config` fingerprint plus
`completed_chunks`, and every shard is written `.partial` then `os.replace`-d, so
an interrupted build resumes without leaving half-written shards. Re-running with
changed settings refuses to resume rather than mixing incompatible shards.
`--chunk-months` is the memory dial.

**Stage 2 -- train over the shards:**

python -m branch_b.train_sharded --shards artifacts\shards --output artifacts\models\tft.ckpt --epochs 10

Only one shard is in memory at a time. Each epoch visits every train shard once in
a seeded-shuffled order, so it is a real epoch over the whole corpus rather than a
sequential drift through time. Restart-safe the same way Branch A's trainer is:
`<output>.progress.json` (`completed_epochs` / `status` / `metrics`, written
atomically), a rolling `<output>.checkpoint.ckpt` reloaded on resume, an
"already complete" early exit, and a final evaluation on the untouched test split.

**Stopping and restarting.** Just re-run the identical command -- there is no
`--resume` flag, the trainer always reads `progress.json` first. Resume is at
*shard* granularity, finer than Branch A's epoch-level `initial_epoch`: every
finished (epoch, shard) pair is recorded in `completed_shards` and committed
immediately after that shard's checkpoint is written, so an interruption costs at
most the shard in flight. Progress is committed only *after* the checkpoint lands
on disk, so a crash mid-shard re-runs that shard rather than skipping work that
was never saved. Shard order is recomputed from `seed + epoch`, so a resumed run
walks the shards in the same order as the original.

Correctness notes:

- The categorical vocabulary is scanned once by the **builder** and written to
  `categorical_manifest.json`; the trainer loads it and never refits. This mirrors
  Branch A's builder owning `symbol_id`/`sector_id` in `CompanyContext`. Refitting
  per shard would remap company embeddings between shards.
- `series_id` is the deliberate exception and *is* refit per shard -- it is
  "company::date", disjoint across shards, a grouping key only, with no embedding.
- Optimizer state resets at shard boundaries (weights carry over). Consider a lower
  `--learning-rate` for later runs.

## RBI policy calendar (admin-editable)

`data/rbi_mpc_dates.csv` holds the RBI Monetary Policy Committee decision dates the
model uses for its `is_rbi_policy_day` and `days_to_next_rbi_policy` features. Add a
row (`date,note`, ISO `YYYY-MM-DD`) whenever RBI publishes its next half-year
calendar, then pass the file on every run:

python -m branch_b.train ... --rbi-calendar-csv ..\data\rbi_mpc_dates.csv

Pass the *same* file to `evaluate` and `tune` -- a different policy calendar changes
the feature values and makes metrics incomparable across runs. Omitting the flag
falls back to the hardcoded tuple in `calendars.py`, which is only complete through
2026-06-05; past that, `days_to_next_rbi_policy` silently returns `horizon_cap`.
A malformed CSV raises `RbiCalendarError` rather than degrading quietly, since a
wrong calendar teaches the model wrong event timing.

Note the model does not "remember" these dates in its weights -- it reads them from
this file each run. Updating the CSV is enough; no retraining is needed for the
model to see newly added future dates at inference time.

## GDELT event coverage (scaling past RELIANCE/TCS)

Only RELIANCE and TCS have real `{SYMBOL}_gdelt_events_daily.csv` files today; every
other symbol silently gets covariates.py's neutral event-intensity default. To fetch
real GDELT coverage for more symbols, use `fetch_gdelt.py` against GDELT's public
BigQuery dataset (requires `pip install google-cloud-bigquery` and a GCP project with
billing enabled -- GDELT itself is free to query up to BigQuery's 1TB/month tier):

python -m branch_b.fetch_gdelt --project my-gcp-project --company-names ../data/nse_company_names.csv --output-dir ../data/events --dry-run

Drop `--dry-run` once the estimated GB scanned looks reasonable. `data/nse_company_names.csv`
only has RELIANCE and TCS filled in as a working example -- you must add the other 528
symbols yourself (e.g. from NSE's official EQUITY_L.csv symbol/company list); this script
does not guess company names, since a wrong alias silently mismatches events to the wrong
stock. See the module docstring in fetch_gdelt.py for the exact schema and the
conflict/cooperation intensity definition used (not confirmed to match how the original
two files were generated, since no source script for those exists in this repo).

