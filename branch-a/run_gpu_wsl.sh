#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -d "$HOME/.venvs/stock-predictor-gpu" ]]; then VENV="$HOME/.venvs/stock-predictor-gpu"; else VENV="$HOME/.venvs/branch-a-gpu"; fi
PYTHON="$VENV/bin/python"
if [[ ! -x "$PYTHON" ]]; then echo "GPU Python environment not found at $VENV. Run the Ubuntu GPU setup first." >&2; exit 1; fi
NVIDIA_ROOT="$VENV/lib/python3.12/site-packages/nvidia"; CUDA_LIBRARIES=""
for library_dir in "$NVIDIA_ROOT"/*/lib; do [[ -d "$library_dir" ]] || continue; CUDA_LIBRARIES="${CUDA_LIBRARIES:+$CUDA_LIBRARIES:}$library_dir"; done
export LD_LIBRARY_PATH="${CUDA_LIBRARIES}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$NVIDIA_ROOT/cuda_nvcc/bin${PATH:+:$PATH}"
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_cuda_data_dir=$NVIDIA_ROOT/cuda_nvcc"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
if [[ $# -lt 1 ]]; then echo "Usage: run_gpu_wsl.sh <tables> [timeframes] [epochs] [max_rows] [experiment_name]" >&2; exit 2; fi
for required in BRANCH_A_MYSQL_HOST BRANCH_A_MYSQL_DATABASE BRANCH_A_MYSQL_USER BRANCH_A_MYSQL_PASSWORD; do [[ -n "${!required:-}" ]] || { echo "Set $required before training." >&2; exit 2; }; done
TABLES="$1"; TIMEFRAMES="${2:-3m,5m,15m,45m,1h,1d}"; EPOCHS="${3:-20}"; MAX_ROWS="${4:-0}"; EXPERIMENT_NAME="${5:-}"; MODEL_SCOPE=""; cd "$ROOT"
[[ "$MAX_ROWS" =~ ^[0-9]+$ ]] || { echo "max_rows must be zero or a positive integer" >&2; exit 2; }
[[ -z "$EXPERIMENT_NAME" || "$EXPERIMENT_NAME" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "invalid experiment_name" >&2; exit 2; }
if [[ -n "$EXPERIMENT_NAME" ]]; then DATA_ROOT="artifacts/experiments/$EXPERIMENT_NAME/tfrecords-contextual"; MODEL_ROOT="artifacts/experiments/$EXPERIMENT_NAME/models"; else DATA_ROOT="artifacts/tfrecords-contextual"; MODEL_ROOT="artifacts/models"; fi
if [[ "$TABLES" == "__ALL__" ]]; then
  MODEL_SCOPE="all_"
  TABLES="$($PYTHON - <<'PYTHON'
import os, mysql.connector
c=mysql.connector.connect(host=os.environ['BRANCH_A_MYSQL_HOST'],port=int(os.environ.get('BRANCH_A_MYSQL_PORT','3306')),database=os.environ['BRANCH_A_MYSQL_DATABASE'],user=os.environ['BRANCH_A_MYSQL_USER'],password=os.environ['BRANCH_A_MYSQL_PASSWORD'],connection_timeout=15)
try:
 q='''SELECT t.table_name FROM company AS c INNER JOIN information_schema.tables AS t ON t.table_schema=DATABASE() AND (UPPER(t.table_name)=UPPER(c.symbol) OR UPPER(t.table_name)=CONCAT(UPPER(c.symbol),'_MINUTE')) AND t.table_type='BASE TABLE' WHERE c.symbol IS NOT NULL AND c.symbol<>'' ORDER BY c.company_id'''
 cur=c.cursor(); cur.execute(q); x=[r[0].strip() for r in cur.fetchall()];
 if not x: raise SystemExit('No company-symbol tables were found in the selected MySQL database.')
 print(','.join(x))
finally: c.close()
PYTHON
)"
  echo "BRANCH A | FULL DATABASE | discovered $(tr ',' '\n' <<< "$TABLES" | wc -l | xargs) company-symbol tables"
elif [[ "$TABLES" =~ ^__COMPANY_ID_RANGE:([0-9]+):([0-9]+)__$ ]]; then
  COMPANY_ID_FROM="${BASH_REMATCH[1]}"; COMPANY_ID_TO="${BASH_REMATCH[2]}"; MODEL_SCOPE="company_${COMPANY_ID_FROM}_${COMPANY_ID_TO}_"
  TABLES="$($PYTHON - "$COMPANY_ID_FROM" "$COMPANY_ID_TO" <<'PYTHON'
import os,sys,mysql.connector
a,b=map(int,sys.argv[1:]); c=mysql.connector.connect(host=os.environ['BRANCH_A_MYSQL_HOST'],port=int(os.environ.get('BRANCH_A_MYSQL_PORT','3306')),database=os.environ['BRANCH_A_MYSQL_DATABASE'],user=os.environ['BRANCH_A_MYSQL_USER'],password=os.environ['BRANCH_A_MYSQL_PASSWORD'],connection_timeout=15)
try:
 q='''SELECT t.table_name FROM company AS c INNER JOIN information_schema.tables AS t ON t.table_schema=DATABASE() AND (UPPER(t.table_name)=UPPER(c.symbol) OR UPPER(t.table_name)=CONCAT(UPPER(c.symbol),'_MINUTE')) AND t.table_type='BASE TABLE' WHERE c.company_id BETWEEN %s AND %s AND c.symbol IS NOT NULL AND c.symbol<>'' ORDER BY c.company_id'''
 cur=c.cursor(); cur.execute(q,(a,b)); x=[r[0].strip() for r in cur.fetchall()]
 if not x: raise SystemExit(f'No stock tables were found for company_id {a} through {b}.')
 print(','.join(x))
finally: c.close()
PYTHON
)"
  echo "BRANCH A | COMPANY IDs $COMPANY_ID_FROM-$COMPANY_ID_TO | discovered $(tr ',' '\n' <<< "$TABLES" | wc -l | xargs) stock tables"
fi
CONTEXT_LABEL="$($PYTHON - "$TABLES" <<'PYTHON'
import os,sys,mysql.connector
x=[s.strip().upper() for s in sys.argv[1].split(',') if s.strip()]; c=mysql.connector.connect(host=os.environ['BRANCH_A_MYSQL_HOST'],port=int(os.environ.get('BRANCH_A_MYSQL_PORT','3306')),database=os.environ['BRANCH_A_MYSQL_DATABASE'],user=os.environ['BRANCH_A_MYSQL_USER'],password=os.environ['BRANCH_A_MYSQL_PASSWORD'],connection_timeout=15)
try:
 cur=c.cursor(); labels=[]
 for symbol in x:
  clean=symbol.replace('_MINUTE',''); cur.execute('SELECT company_id,symbol FROM company WHERE UPPER(symbol)=%s',(clean,)); r=cur.fetchone(); labels.append(symbol if r is None else f'{r[1]} (company_id={r[0]})')
 print('; '.join(labels))
finally: c.close()
PYTHON
)"
echo "BRANCH A | DATASET | $CONTEXT_LABEL"
echo "BRANCH A | TFRECORDS | symbols=$CONTEXT_LABEL | timeframes=$TIMEFRAMES | max_source_rows=$MAX_ROWS | experiment=${EXPERIMENT_NAME:-default}"
"$PYTHON" -m app.resumable_contextual_tfrecord_builder --tables "$TABLES" --timeframes "$TIMEFRAMES" --output "$DATA_ROOT" --max-rows "$MAX_ROWS"
IFS=',' read -ra FRAME_LIST <<< "$TIMEFRAMES"
for timeframe in "${FRAME_LIST[@]}"; do
  timeframe="$(echo "$timeframe" | xargs)"; [[ -n "$timeframe" ]] || continue
  echo "BRANCH A | TRAINING | timeframe=$timeframe | symbols=$CONTEXT_LABEL | device=GPU"
  "$PYTHON" -m app.resumable_contextual_training_v2 --data-dir "$DATA_ROOT" --timeframe "$timeframe" --output "$MODEL_ROOT/contextual_branch_a_${MODEL_SCOPE}${timeframe}.keras" --epochs "$EPOCHS"
done
