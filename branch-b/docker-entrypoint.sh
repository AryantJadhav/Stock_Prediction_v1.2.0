#!/usr/bin/env bash
# Default entrypoint: export from MySQL (once) -> build shards -> train.
#
# This is the Branch B equivalent of Branch A's train_all.py per-company loop,
# adapted to Branch B's per-STAGE granularity: export is a one-time corpus-wide
# step (not repeated per symbol), then build_shards and train_sharded are each
# independently resumable via their own build-state.json / progress.json, so
# stopping this container and re-running the image picks up where it left off
# rather than starting over.
#
# All three stages read/write under /branch-b/data and /branch-b/artifacts,
# which must be host bind mounts -- see the Dockerfile note on why artifacts
# are never baked into the image.
set -euo pipefail

DATA_DIR="/branch-b/data/parquet_stocks"
SHARDS_DIR="/branch-b/artifacts/shards"
MODEL_OUTPUT="/branch-b/artifacts/models/tft.ckpt"
TODAY="$(date -u +%F)"

echo "======================================================================"
echo "branch-b pipeline  as-of=${TODAY}"
echo "data: ${DATA_DIR}"
echo "shards: ${SHARDS_DIR}"
echo "model: ${MODEL_OUTPUT}"
echo "======================================================================"

# --- Stage 0: export from MySQL, once -------------------------------------
#
# Skipped if the per-stock directory already has a manifest -- export_mysql.py
# itself refuses to write into a non-empty target directory, so this check
# also prevents a hard failure on every restart after the first successful run.
if [ -f "${DATA_DIR}/manifest.json" ]; then
    echo "[export] ${DATA_DIR}/manifest.json already exists - skipping export"
else
    echo "[export] building per-stock Parquet corpus from MySQL -> ${DATA_DIR}"
    mkdir -p "$(dirname "${DATA_DIR}")"
    python -m branch_b.export_mysql --per-stock-dir "${DATA_DIR}"
fi

# --- Optional covariate files -----------------------------------------------
#
# Mounted, not baked in, same reasoning as artifacts: these are small enough
# to not matter for image size, but they are host-editable inputs (the RBI
# calendar in particular is meant to be updated every six months per
# BRANCH_B_GUIDE.md), so baking them in would mean a rebuild every time one
# changes. Each is genuinely optional -- covariates.py degrades to neutral
# defaults, and calendars.py falls back to its hardcoded RBI tuple, so a
# missing file here is not a reason to fail the run.
COVARIATE_ARGS=()
[ -f /branch-b/data/macro/VIX.csv ] && COVARIATE_ARGS+=(--macro-vix-csv /branch-b/data/macro/VIX.csv)
[ -d /branch-b/data/events ] && COVARIATE_ARGS+=(--events-dir /branch-b/data/events)
[ -f /branch-b/data/rbi_mpc_dates.csv ] && COVARIATE_ARGS+=(--rbi-calendar-csv /branch-b/data/rbi_mpc_dates.csv)

# --- Stage 1: build shards ---------------------------------------------------
#
# Restart-safe on its own (build-state.json + completed_chunks), so re-running
# this unconditionally on every container start is correct and cheap once the
# first pass has completed -- it reads the manifest, sees every chunk already
# committed, and exits in seconds.
echo "[build] building shards -> ${SHARDS_DIR}"
python -m branch_b.build_shards \
    --data "${DATA_DIR}" \
    --as-of "${TODAY}" \
    --start "${BRANCH_B_TRAIN_START:-2020-01-01}" \
    --end "${BRANCH_B_TRAIN_END:-$TODAY}" \
    --chunk-months "${BRANCH_B_CHUNK_MONTHS:-3}" \
    --output "${SHARDS_DIR}" \
    "${COVARIATE_ARGS[@]}"

# --- Stage 2: train over the shards -----------------------------------------
#
# Also restart-safe (progress.json at shard granularity) -- see README.md,
# "Stopping and restarting". No --resume flag by design: it always reads
# progress.json first, so re-running this exact command is the correct way
# to continue after any interruption, including this container restarting.
echo "[train] training -> ${MODEL_OUTPUT}"
mkdir -p "$(dirname "${MODEL_OUTPUT}")"
python -m branch_b.train_sharded \
    --shards "${SHARDS_DIR}" \
    --output "${MODEL_OUTPUT}" \
    --epochs "${BRANCH_B_EPOCHS:-10}" \
    --batch-size "${BRANCH_B_BATCH_SIZE:-128}"

echo "======================================================================"
echo "branch-b pipeline finished"
echo "======================================================================"
