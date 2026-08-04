#!/usr/bin/env bash
# =============================================================
#  Branch A – PER-COMPANY Sequential Training Worker
#
#  For every company in the database:
#    1. Build TFRecords for that one company (resumable)
#    2. Train 6 models (one per timeframe) using only
#       that company's own data
#
#  Output naming:
#    artifacts/models/per_company/company{id}_{SYMBOL}_{tf}.keras
#
#  Fully resumable — safe to stop and restart anytime.
#  Run via nohup so RTX 4090 keeps training after terminal close.
# =============================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$ROOT/logs"
mkdir -p "$LOG_DIR"

# ── Logger ───────────────────────────────────────────────────
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_DIR/training_per_company.log"; }
log_section() {
  log ""
  log "══════════════════════════════════════════════════════"
  log "  $*"
  log "══════════════════════════════════════════════════════"
}

log_section "Branch A | PER-COMPANY Training Worker START"

# ── Virtual environment ──────────────────────────────────────
if [[ -d "$HOME/.venvs/stock-predictor-gpu" ]]; then
  VENV="$HOME/.venvs/stock-predictor-gpu"
else
  VENV="$HOME/.venvs/branch-a-gpu"
fi
PYTHON="$VENV/bin/python"
[[ -x "$PYTHON" ]] || { log "ERROR: GPU Python not found at $VENV. Run GPU setup first."; exit 1; }
log "Python : $PYTHON"

# ── CUDA paths (matches run_gpu_wsl.sh) ──────────────────────
NVIDIA_ROOT="$VENV/lib/python3.12/site-packages/nvidia"
CUDA_LIBRARIES=""
for library_dir in "$NVIDIA_ROOT"/*/lib; do
  [[ -d "$library_dir" ]] || continue
  CUDA_LIBRARIES="${CUDA_LIBRARIES:+$CUDA_LIBRARIES:}$library_dir"
done
export LD_LIBRARY_PATH="${CUDA_LIBRARIES}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$NVIDIA_ROOT/cuda_nvcc/bin${PATH:+:$PATH}"
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_cuda_data_dir=$NVIDIA_ROOT/cuda_nvcc"
export TF_FORCE_GPU_ALLOW_GROWTH=true
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

# ── Load credentials ─────────────────────────────────────────
ENV_FILE="$ROOT/.env.training"
[[ -f "$ENV_FILE" ]] || { log "ERROR: .env.training not found. Run start_train_per_company.ps1 first."; exit 1; }
set -a; source "$ENV_FILE"; set +a

for v in BRANCH_A_MYSQL_HOST BRANCH_A_MYSQL_DATABASE BRANCH_A_MYSQL_USER BRANCH_A_MYSQL_PASSWORD; do
  [[ -n "${!v:-}" ]] || { log "ERROR: $v not set in .env.training"; exit 1; }
done

# ── Config ────────────────────────────────────────────────────
TIMEFRAMES="3m,5m,15m,45m,1h,1d"
EPOCHS=20
TFRECORD_DIR="$ROOT/artifacts/tfrecords-contextual"
MODEL_DIR="$ROOT/artifacts/models/per_company"
START_FROM="${START_FROM:-1}"   # Skip companies before this index (1-based)
mkdir -p "$MODEL_DIR"

log "Timeframes : $TIMEFRAMES"
log "Epochs     : $EPOCHS"
log "Model dir  : $MODEL_DIR"
log "Start from : company index $START_FROM"

cd "$ROOT"

# ── Step 1: Fetch all (company_id, symbol, table_name) ───────
log_section "Step 1 — Fetching company list from MySQL"

COMPANY_LIST=$("$PYTHON" - <<'PYEOF'
import os, json
import mysql.connector

conn = mysql.connector.connect(
    host=os.environ['BRANCH_A_MYSQL_HOST'],
    port=int(os.environ.get('BRANCH_A_MYSQL_PORT', '3306')),
    database=os.environ['BRANCH_A_MYSQL_DATABASE'],
    user=os.environ['BRANCH_A_MYSQL_USER'],
    password=os.environ['BRANCH_A_MYSQL_PASSWORD'],
    connection_timeout=15,
)
try:
    cursor = conn.cursor()
    cursor.execute('''
        SELECT c.company_id, c.symbol, t.table_name
        FROM company AS c
        INNER JOIN information_schema.tables AS t
            ON t.table_schema = DATABASE()
           AND (UPPER(t.table_name) = UPPER(c.symbol)
             OR UPPER(t.table_name) = CONCAT(UPPER(c.symbol), '_MINUTE'))
           AND t.table_type = 'BASE TABLE'
        WHERE c.symbol IS NOT NULL AND c.symbol <> ''
        ORDER BY c.company_id
    ''')
    rows = [{"id": r[0], "symbol": r[1].strip(), "table": r[2].strip()} for r in cursor.fetchall()]
    print(json.dumps(rows))
finally:
    conn.close()
PYEOF
)

TOTAL_COMPANIES=$(echo "$COMPANY_LIST" | "$PYTHON" -c "import json,sys; print(len(json.load(sys.stdin)))")
log "Found $TOTAL_COMPANIES companies to train"

# ── Step 2: Loop over every company ──────────────────────────
log_section "Step 2 — Per-company training loop ($TOTAL_COMPANIES companies × 6 timeframes)"

COMPANY_IDX=0
COMPANY_DONE=0
COMPANY_SKIPPED=0
COMPANY_FAILED=0

echo "$COMPANY_LIST" | "$PYTHON" -c "
import json, sys
rows = json.load(sys.stdin)
for r in rows:
    print(r['id'], r['symbol'], r['table'])
" > /tmp/_company_list.txt

while IFS=' ' read -r COMPANY_ID SYMBOL TABLE_NAME; do

  COMPANY_IDX=$((COMPANY_IDX + 1))
  SAFE_SYMBOL=$(echo "$SYMBOL" | tr '&' '_' | tr ' ' '_')
  PREFIX="company${COMPANY_ID}_${SAFE_SYMBOL}"

  # Skip companies before START_FROM index
  if [[ "$COMPANY_IDX" -lt "$START_FROM" ]]; then
    continue
  fi

  log "[$COMPANY_IDX/$TOTAL_COMPANIES] ── Company $COMPANY_ID | $SYMBOL ──────────────"

  # ── Build TFRecords for this one company (resumable) ──────
  log "[$COMPANY_IDX/$TOTAL_COMPANIES]   Building TFRecords for $SYMBOL..."
  BUILD_OK=true
  "$PYTHON" -m app.resumable_contextual_tfrecord_builder \
    --tables "$TABLE_NAME" \
    --timeframes "$TIMEFRAMES" \
    --output "$TFRECORD_DIR" \
    2>&1 | tee -a "$LOG_DIR/training_per_company.log" || BUILD_OK=false

  if [[ "$BUILD_OK" == "false" ]]; then
    log "[$COMPANY_IDX/$TOTAL_COMPANIES]   WARNING: TFRecord build failed for $SYMBOL — skipping training"
    COMPANY_FAILED=$((COMPANY_FAILED + 1))
    continue
  fi

  # ── Train each timeframe for this company ─────────────────
  IFS=',' read -ra FRAME_LIST <<< "$TIMEFRAMES"
  ALL_TF_DONE=true

  for timeframe in "${FRAME_LIST[@]}"; do
    timeframe="$(echo "$timeframe" | xargs)"
    [[ -n "$timeframe" ]] || continue

    OUTPUT="$MODEL_DIR/${PREFIX}_${timeframe}.keras"
    PROGRESS="${OUTPUT%.keras}.progress.json"
    SYMBOL_DATA_DIR="$TFRECORD_DIR/timeframe=${timeframe}/symbol=${SAFE_SYMBOL}"

    # Skip if no data was built for this timeframe
    if [[ ! -d "$SYMBOL_DATA_DIR" ]]; then
      log "[$COMPANY_IDX/$TOTAL_COMPANIES]   SKIP  tf=$timeframe — no TFRecord data (too few candles?)"
      continue
    fi

    # Skip if already complete
    if [[ -f "$PROGRESS" && -f "$OUTPUT" ]]; then
      IS_DONE=$("$PYTHON" -c "
import json, sys
d = json.load(open('$PROGRESS'))
print('yes' if d.get('status')=='complete' and int(d.get('completed_epochs',0))>=$EPOCHS else 'no')
" 2>/dev/null || echo "no")
      if [[ "$IS_DONE" == "yes" ]]; then
        log "[$COMPANY_IDX/$TOTAL_COMPANIES]   SKIP  tf=$timeframe — already complete"
        continue
      fi
    fi

    log "[$COMPANY_IDX/$TOTAL_COMPANIES]   TRAIN tf=$timeframe → ${PREFIX}_${timeframe}.keras"
    TRAIN_OK=true
    "$PYTHON" -m app.resumable_contextual_training_v2 \
      --data-dir   "$TFRECORD_DIR" \
      --symbol     "$SAFE_SYMBOL" \
      --timeframe  "$timeframe" \
      --output     "$OUTPUT" \
      --epochs     "$EPOCHS" \
      2>&1 | tee -a "$LOG_DIR/training_per_company.log" || TRAIN_OK=false

    if [[ "$TRAIN_OK" == "false" ]]; then
      log "[$COMPANY_IDX/$TOTAL_COMPANIES]   WARNING: Training failed for $SYMBOL tf=$timeframe — continuing"
      ALL_TF_DONE=false
    else
      log "[$COMPANY_IDX/$TOTAL_COMPANIES]   DONE  tf=$timeframe ✓"
    fi
  done

  if [[ "$ALL_TF_DONE" == "true" ]]; then
    COMPANY_DONE=$((COMPANY_DONE + 1))
    log "[$COMPANY_IDX/$TOTAL_COMPANIES]   ✅ $SYMBOL — all timeframes done"
  fi

done < /tmp/_company_list.txt

# ── Summary ───────────────────────────────────────────────────
log_section "ALL DONE — Per-company training complete"
log "Total companies processed : $TOTAL_COMPANIES"
log "Models saved in           : $MODEL_DIR"
log "Finished at               : $(date '+%Y-%m-%d %H:%M:%S')"
