#!/usr/bin/env bash
# =============================================================
#  Branch A – Company 2-40 | Sequential Training Worker
#  Runs inside WSL2 Ubuntu-24.04 with RTX 4090 GPU.
#  Designed to run detached (nohup) – survives terminal close.
# =============================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$ROOT/logs"
mkdir -p "$LOG_DIR"

# ── Timestamp logger ─────────────────────────────────────────
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_DIR/training_2_40.log"; }
log_section() { log ""; log "══════════════════════════════════════════════"; log "  $*"; log "══════════════════════════════════════════════"; }

log_section "Branch A | Company 2-40 Training Worker START"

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
log "Python: $PYTHON"

# ── CUDA library paths (same as run_gpu_wsl.sh) ──────────────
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
  log "ERROR: $ENV_FILE not found. Run start_train_2_40.ps1 first."
  exit 1
fi

# Validate required env vars
for required in BRANCH_A_MYSQL_HOST BRANCH_A_MYSQL_DATABASE BRANCH_A_MYSQL_USER BRANCH_A_MYSQL_PASSWORD; do
  if [[ -z "${!required:-}" ]]; then
    log "ERROR: $required is not set in .env.training"
    exit 1
  fi
done

# ── Training config ──────────────────────────────────────────
COMPANY_FROM=2
COMPANY_TO=40
TIMEFRAMES="3m,5m,15m,45m,1h,1d"
EPOCHS=20
MODEL_SCOPE="company_${COMPANY_FROM}_${COMPANY_TO}_"
TFRECORD_DIR="$ROOT/artifacts/tfrecords-contextual"
MODEL_DIR="$ROOT/artifacts/models"

log "Company range : $COMPANY_FROM – $COMPANY_TO"
log "Timeframes    : $TIMEFRAMES"
log "Epochs        : $EPOCHS"
log "Model prefix  : contextual_branch_a_${MODEL_SCOPE}<timeframe>.keras"

cd "$ROOT"

# ── Step 1: Resolve symbols from MySQL ───────────────────────
log_section "Step 1 / 3 — Resolving stock symbols from MySQL"

TABLES="$("$PYTHON" - "$COMPANY_FROM" "$COMPANY_TO" <<'PYEOF'
import os, sys
import mysql.connector

start_id = int(sys.argv[1])
end_id   = int(sys.argv[2])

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
        WHERE c.company_id BETWEEN %s AND %s
          AND c.symbol IS NOT NULL AND c.symbol <> ''
        ORDER BY c.company_id
    ''', (start_id, end_id))
    symbols = [row[0].strip() for row in cursor.fetchall()]
    if not symbols:
        raise SystemExit(f'No stock tables found for company_id {start_id}-{end_id}.')
    print(','.join(symbols))
finally:
    conn.close()
PYEOF
)"

SYMBOL_COUNT=$(tr ',' '\n' <<< "$TABLES" | wc -l | xargs)
FIRST_FEW=$(tr ',' '\n' <<< "$TABLES" | head -5 | tr '\n' ', ')
log "Found $SYMBOL_COUNT symbols. First few: ${FIRST_FEW%,}..."

# ── Step 2: Build TFRecords (resumable — safe to re-run) ─────
log_section "Step 2 / 3 — Building TFRecords (resumable)"
log "Output: $TFRECORD_DIR"

"$PYTHON" -m app.resumable_contextual_tfrecord_builder \
  --tables "$TABLES" \
  --timeframes "$TIMEFRAMES" \
  --output "$TFRECORD_DIR"

log "TFRecord build complete."

# ── Step 3: Train each timeframe one by one ──────────────────
log_section "Step 3 / 3 — Sequential model training"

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
    STATUS=$("$PYTHON" -c "
import json, sys
d = json.load(open('$PROGRESS'))
done = d.get('status') == 'complete' and int(d.get('completed_epochs', 0)) >= $EPOCHS
print('complete' if done else 'incomplete')
" 2>/dev/null || echo "incomplete")
    if [[ "$STATUS" == "complete" ]]; then
      log "[$IDX/$TOTAL] SKIP  timeframe=$timeframe — already complete (20/20 epochs)"
      SKIPPED=$((SKIPPED + 1))
      continue
    fi
  fi

  log "[$IDX/$TOTAL] START timeframe=$timeframe"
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
log_section "ALL DONE"
log "Company range : $COMPANY_FROM – $COMPANY_TO"
log "Newly trained : $TRAINED model(s)"
log "Skipped       : $SKIPPED model(s) (already complete)"
log "Models saved in: $MODEL_DIR"
log "Finished at $(date '+%Y-%m-%d %H:%M:%S')"
