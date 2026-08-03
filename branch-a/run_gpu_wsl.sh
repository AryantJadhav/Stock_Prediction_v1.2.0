#!/usr/bin/env bash
# Branch A GPU runner. It runs in Ubuntu WSL2 but writes artifacts on D:.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -d "$HOME/.venvs/stock-predictor-gpu" ]]; then
  VENV="$HOME/.venvs/stock-predictor-gpu"
else
  VENV="$HOME/.venvs/branch-a-gpu"
fi
PYTHON="$VENV/bin/python"

if [[ ! -x "$PYTHON" ]]; then
  echo "GPU Python environment not found at $VENV. Run the Ubuntu GPU setup first." >&2
  exit 1
fi

# TensorFlow's CUDA wheels install their libraries inside the virtual environment.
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

if [[ $# -lt 1 ]]; then
  echo "Usage: run_gpu_wsl.sh <tables> [timeframes] [epochs]" >&2
  exit 2
fi

for required in BRANCH_A_MYSQL_HOST BRANCH_A_MYSQL_DATABASE BRANCH_A_MYSQL_USER BRANCH_A_MYSQL_PASSWORD; do
  if [[ -z "${!required:-}" ]]; then
    echo "Set $required before training." >&2
    exit 2
  fi
done

TABLES="$1"
TIMEFRAMES="${2:-3m,5m,15m,45m,1h,1d}"
EPOCHS="${3:-20}"
MODEL_SCOPE=""
cd "$ROOT"

# __ALL__ means every actual stock table registered in the company catalogue.
# It deliberately excludes metadata, system, and unrelated MySQL tables.
if [[ "$TABLES" == "__ALL__" ]]; then
  MODEL_SCOPE="all_"
  TABLES="$($PYTHON - <<'PYTHON'
import os
import mysql.connector

connection = mysql.connector.connect(
    host=os.environ['BRANCH_A_MYSQL_HOST'],
    port=int(os.environ.get('BRANCH_A_MYSQL_PORT', '3306')),
    database=os.environ['BRANCH_A_MYSQL_DATABASE'],
    user=os.environ['BRANCH_A_MYSQL_USER'],
    password=os.environ['BRANCH_A_MYSQL_PASSWORD'],
    connection_timeout=15,
)
try:
    cursor = connection.cursor()
    cursor.execute('''
        SELECT t.table_name
        FROM company AS c
        INNER JOIN information_schema.tables AS t
            ON t.table_schema = DATABASE()
           AND (UPPER(t.table_name) = UPPER(c.symbol) OR UPPER(t.table_name) = CONCAT(UPPER(c.symbol), '_MINUTE'))
           AND t.table_type = 'BASE TABLE'
        WHERE c.symbol IS NOT NULL AND c.symbol <> ''
        ORDER BY c.company_id
    ''')
    symbols = [row[0].strip() for row in cursor.fetchall()]
    if not symbols:
        raise SystemExit('No company-symbol tables were found in the selected MySQL database.')
    print(','.join(symbols))
finally:
    connection.close()
PYTHON
)"
  echo "BRANCH A | FULL DATABASE | discovered $(tr ',' '\n' <<< "$TABLES" | wc -l | xargs) company-symbol tables"
elif [[ "$TABLES" =~ ^__COMPANY_ID_RANGE:([0-9]+):([0-9]+)__$ ]]; then
  COMPANY_ID_FROM="${BASH_REMATCH[1]}"
  COMPANY_ID_TO="${BASH_REMATCH[2]}"
  MODEL_SCOPE="company_${COMPANY_ID_FROM}_${COMPANY_ID_TO}_"
  TABLES="$($PYTHON - "$COMPANY_ID_FROM" "$COMPANY_ID_TO" <<'PYTHON'
import os
import sys
import mysql.connector

start_id, end_id = (int(item) for item in sys.argv[1:3])
connection = mysql.connector.connect(
    host=os.environ['BRANCH_A_MYSQL_HOST'],
    port=int(os.environ.get('BRANCH_A_MYSQL_PORT', '3306')),
    database=os.environ['BRANCH_A_MYSQL_DATABASE'],
    user=os.environ['BRANCH_A_MYSQL_USER'],
    password=os.environ['BRANCH_A_MYSQL_PASSWORD'],
    connection_timeout=15,
)
try:
    cursor = connection.cursor()
    cursor.execute('''
        SELECT t.table_name
        FROM company AS c
        INNER JOIN information_schema.tables AS t
            ON t.table_schema = DATABASE()
           AND (UPPER(t.table_name) = UPPER(c.symbol) OR UPPER(t.table_name) = CONCAT(UPPER(c.symbol), '_MINUTE'))
           AND t.table_type = 'BASE TABLE'
        WHERE c.company_id BETWEEN %s AND %s
          AND c.symbol IS NOT NULL AND c.symbol <> ''
        ORDER BY c.company_id
    ''', (start_id, end_id))
    symbols = [row[0].strip() for row in cursor.fetchall()]
    if not symbols:
        raise SystemExit(f'No stock tables were found for company_id {start_id} through {end_id}.')
    print(','.join(symbols))
finally:
    connection.close()
PYTHON
)"
  echo "BRANCH A | COMPANY IDs $COMPANY_ID_FROM-$COMPANY_ID_TO | discovered $(tr ',' '\n' <<< "$TABLES" | wc -l | xargs) stock tables"
fi

# Resolve the human-readable identity once. Training itself uses the TFRecord
# category features, while this label keeps the live terminal output auditable.
CONTEXT_LABEL="$($PYTHON - "$TABLES" <<'PYTHON'
import os
import sys

import mysql.connector

symbols = [item.strip().upper() for item in sys.argv[1].split(',') if item.strip()]
connection = mysql.connector.connect(
    host=os.environ['BRANCH_A_MYSQL_HOST'],
    port=int(os.environ.get('BRANCH_A_MYSQL_PORT', '3306')),
    database=os.environ['BRANCH_A_MYSQL_DATABASE'],
    user=os.environ['BRANCH_A_MYSQL_USER'],
    password=os.environ['BRANCH_A_MYSQL_PASSWORD'],
    connection_timeout=15,
)
try:
    cursor = connection.cursor()
    labels = []
    for symbol in symbols:
        clean_sym = symbol.replace('_MINUTE', '')
        cursor.execute('SELECT company_id, symbol FROM company WHERE UPPER(symbol) = %s', (clean_sym,))
        record = cursor.fetchone()
        if record is None:
            labels.append(symbol)
        else:
            labels.append(f'{record[1]} (company_id={record[0]})')
    print('; '.join(labels))
finally:
    connection.close()
PYTHON
)"

echo "BRANCH A | DATASET | $CONTEXT_LABEL"
echo "BRANCH A | TFRECORDS | symbols=$CONTEXT_LABEL | timeframes=$TIMEFRAMES"
"$PYTHON" -m app.resumable_contextual_tfrecord_builder --tables "$TABLES" --timeframes "$TIMEFRAMES" --output artifacts/tfrecords-contextual

IFS=',' read -ra FRAME_LIST <<< "$TIMEFRAMES"
for timeframe in "${FRAME_LIST[@]}"; do
  timeframe="$(echo "$timeframe" | xargs)"
  [[ -n "$timeframe" ]] || continue
  echo "BRANCH A | TRAINING | timeframe=$timeframe | symbols=$CONTEXT_LABEL | device=GPU"
  "$PYTHON" -m app.resumable_contextual_training_v2 --data-dir artifacts/tfrecords-contextual --timeframe "$timeframe" --output "artifacts/models/contextual_branch_a_${MODEL_SCOPE}${timeframe}.keras" --epochs "$EPOCHS"
done
