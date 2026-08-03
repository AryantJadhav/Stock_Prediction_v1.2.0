#!/usr/bin/env bash
# =============================================================
#  Branch A – FULL DATABASE Sequential Training Worker
#  Uses __ALL__ mode: auto-discovers every registered company
#  from MySQL, builds TFRecords, then trains one timeframe
#  at a time so the RTX 4090 runs uninterrupted.
#
#  Designed for nohup — survives terminal/session close.
#  Both TFRecord building and model training are resumable.
# =============================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$ROOT/logs"
mkdir -p "$LOG_DIR"

# ── Timestamp logger ─────────────────────────────────────────
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_DIR/training_full.log"; }
log_section() {
  log ""
  log "══════════════════════════════════════════════════════"
  log "  $*"
  log "══════════════════════════════════════════════════════"
}

log_section "Branch A | FULL DATABASE Training Worker START"

# ── Virtual environment ──────────────────────────────────────
if [[ -d "$HOME/.venvs/stock-predictor-gpu" ]]; then
  VENV="$HOME/.venvs/stock-predictor-gpu"
else
  VENV="$HOME/.venvs/branch-a-gpu"
fi
PYTHON="$VENV/bin/python"

if [[ ! -x "$PYTHON" ]]; then
  log "ERROR: GPU Python not found at $VENV. Run GPU setup first."
  exit 1
fi
log "Python : $PYTHON"

# ── CUDA library paths (matches run_gpu_wsl.sh exactly) ──────
NVIDIA_ROOT="$VENV/lib/python3.12/site-packages/nvidia"
CUDA_LIBRARIES=""
for library_dir in "$NVIDIA_ROOT"/*/lib; do
  [[ -d "$library_dir" ]] || continue
  CUDA_LIBRARIES="${CUDA_LIBRARIES:+$CUDA_LIBRARIES:}$library_dir"
done
export LD_LIBRARY_PATH="${CUDA_LIBRARIES}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$NVIDIA_ROOT/cuda_nvcc/bin${PATH:+:$PATH}"
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_cuda_data_dir=$NVIDIA_ROOT/cuda_nvcc"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

# ── Load MySQL credentials from .env.training ────────────────
ENV_FILE="$ROOT/.env.training"
if [[ -f "$ENV_FILE" ]]; then
  log "Loading credentials from .env.training"
  set -a
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +a
else
  log "ERROR: $ENV_FILE not found. Run start_train_full.ps1 first."
  exit 1
fi

for required in BRANCH_A_MYSQL_HOST BRANCH_A_MYSQL_DATABASE BRANCH_A_MYSQL_USER BRANCH_A_MYSQL_PASSWORD; do
  if [[ -z "${!required:-}" ]]; then
    log "ERROR: $required is not set in .env.training"
    exit 1
  fi
done

# ── Training config ──────────────────────────────────────────
TIMEFRAMES="3m,5m,15m,45m,1h,1d"
EPOCHS=20
MODEL_SCOPE="all_"
TFRECORD_DIR="$ROOT/artifacts/tfrecords-contextual"
MODEL_DIR="$ROOT/artifacts/models"

log "Mode       : FULL DATABASE (__ALL__)"
log "Timeframes : $TIMEFRAMES"
log "Epochs     : $EPOCHS"
log "Model name : contextual_branch_a_all_<timeframe>.keras"

cd "$ROOT"

# ── Step 1: Discover ALL company-symbol tables from MySQL ─────
log_section "Step 1 / 3 — Discovering all company symbols from MySQL"

TABLES="$("$PYTHON" - <<'PYEOF'
import os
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
        SELECT t.table_name
        FROM company AS c
        INNER JOIN information_schema.tables AS t
            ON t.table_schema = DATABASE()
           AND (UPPER(t.table_name) = UPPER(c.symbol)
             OR UPPER(t.table_name) = CONCAT(UPPER(c.symbol), '_MINUTE'))
           AND t.table_type = 'BASE TABLE'
        WHERE c.symbol IS NOT NULL AND c.symbol <> ''
        ORDER BY c.company_id
    ''')
    symbols = [row[0].strip() for row in cursor.fetchall()]
    if not symbols:
        raise SystemExit('No company-symbol tables found in the database.')
    # Print summary to stderr, symbols to stdout
    import sys
    print(f'Discovered {len(symbols)} symbols (company_id range: checking...)', file=sys.stderr)
    print(','.join(symbols))
finally:
    conn.close()
PYEOF
)"

SYMBOL_COUNT=$(tr ',' '\n' <<< "$TABLES" | wc -l | xargs)
FIRST_5=$(tr ',' '\n' <<< "$TABLES" | head -5 | tr '\n' ', ')
LAST_5=$(tr ',' '\n' <<< "$TABLES" | tail -5 | tr '\n' ', ')
log "Found $SYMBOL_COUNT total symbols"
log "First 5 : ${FIRST_5%,}"
log "Last  5 : ${LAST_5%,}"

# Also log the exact company_id min/max
"$PYTHON" - <<PYEOF
import os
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
        SELECT MIN(c.company_id), MAX(c.company_id), COUNT(DISTINCT c.company_id)
        FROM company AS c
        INNER JOIN information_schema.tables AS t
            ON t.table_schema = DATABASE()
           AND (UPPER(t.table_name) = UPPER(c.symbol)
             OR UPPER(t.table_name) = CONCAT(UPPER(c.symbol), '_MINUTE'))
           AND t.table_type = 'BASE TABLE'
        WHERE c.symbol IS NOT NULL AND c.symbol <> ''
    ''')
    row = cursor.fetchone()
    print(f"[$(date '+%Y-%m-%d %H:%M:%S')] Company ID range: {row[0]} – {row[2]} | Total: {row[2]} companies", flush=True)
finally:
    conn.close()
PYEOF

# ── Step 2: Build TFRecords for ALL symbols (resumable) ──────
log_section "Step 2 / 3 — Building TFRecords for ALL $SYMBOL_COUNT symbols (resumable)"
log "Output dir : $TFRECORD_DIR"
log "This will skip symbols/timeframes already built."

"$PYTHON" -m app.resumable_contextual_tfrecord_builder \
  --tables "$TABLES" \
  --timeframes "$TIMEFRAMES" \
  --output "$TFRECORD_DIR"

log "TFRecord build complete for all $SYMBOL_COUNT symbols."

# ── Step 3: Train each timeframe one by one ──────────────────
log_section "Step 3 / 3 — Sequential model training (one timeframe at a time)"

IFS=',' read -ra FRAME_LIST <<< "$TIMEFRAMES"
TOTAL=${#FRAME_LIST[@]}
IDX=0
SKIPPED=0
TRAINED=0

for timeframe in "${FRAME_LIST[@]}"; do
  timeframe="$(echo "$timeframe" | xargs)"
  [[ -n "$timeframe" ]] || continue
  IDX=$((IDX + 1))

  OUTPUT="$MODEL_DIR/contextual_branch_a_${MODEL_SCOPE}${timeframe}.keras"
  PROGRESS="${OUTPUT%.keras}.progress.json"

  # ── Skip if already fully complete ──────────────────────────
  if [[ -f "$PROGRESS" && -f "$OUTPUT" ]]; then
    DONE=$("$PYTHON" -c "
import json, sys
d = json.load(open('$PROGRESS'))
done = d.get('status') == 'complete' and int(d.get('completed_epochs', 0)) >= $EPOCHS
print('yes' if done else 'no')
" 2>/dev/null || echo "no")
    if [[ "$DONE" == "yes" ]]; then
      log "[$IDX/$TOTAL] SKIP  timeframe=$timeframe — already complete (${EPOCHS}/${EPOCHS} epochs)"
      SKIPPED=$((SKIPPED + 1))
      continue
    fi
  fi

  log "[$IDX/$TOTAL] START timeframe=$timeframe | using $SYMBOL_COUNT symbols"
  log "             Output → $OUTPUT"

  "$PYTHON" -m app.resumable_contextual_training_v2 \
    --data-dir "$TFRECORD_DIR" \
    --timeframe "$timeframe" \
    --output "$OUTPUT" \
    --epochs "$EPOCHS"

  TRAINED=$((TRAINED + 1))
  log "[$IDX/$TOTAL] DONE  timeframe=$timeframe ✓"
done

# ── Final summary ────────────────────────────────────────────
log_section "ALL DONE — Full database training complete"
log "Total symbols trained on : $SYMBOL_COUNT"
log "Models newly trained     : $TRAINED"
log "Models skipped (done)    : $SKIPPED"
log "Models saved in          : $MODEL_DIR"
log "Finished at              : $(date '+%Y-%m-%d %H:%M:%S')"
