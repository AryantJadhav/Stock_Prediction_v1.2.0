#!/usr/bin/env bash
# Full Branch A run: build every symbol, then train every timeframe.
#
# Estimates disk first and refuses to start if it will not fit. That check is
# not caution for its own sake -- each record holds a 6-channel 60x60 image, so
# a full 519-symbol six-timeframe build runs to petabytes. The failure mode
# without it is a filled disk hours in, with partial shards everywhere.
#
# Resumable throughout. Re-running skips completed chunks and completed epochs,
# so an interrupted run continues rather than restarting.
#
# Usage:
#   ./run_full_training.sh estimate --limit 50
#   ./run_full_training.sh build    --limit 50 --since 2020-01-01
#   ./run_full_training.sh train    --timeframes 15m,1h
#   ./run_full_training.sh all      --limit 50 --since 2020-01-01
#
# Environment: BRANCH_A_MYSQL_* and optionally BRANCH_A_VENV, as run_phase1.sh.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

EXPERIMENT="${EXPERIMENT:-branch_a_full}"
TIMEFRAMES="3m,5m,15m,45m,1h,1d"
SYMBOLS=""
LIMIT=0
SINCE=""
EPOCHS=30
BATCH=128
K=0.7
ASSUME_YES=0

COMMAND="${1:-estimate}"; shift || true
while [[ $# -gt 0 ]]; do
  case "$1" in
    --symbols) SYMBOLS="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --since) SINCE="$2"; shift 2 ;;
    --timeframes) TIMEFRAMES="$2"; shift 2 ;;
    --experiment) EXPERIMENT="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --batch-size) BATCH="$2"; shift 2 ;;
    --k) K="$2"; shift 2 ;;
    --yes) ASSUME_YES=1; shift ;;
    *) echo "unknown option: $1" >&2; exit 1 ;;
  esac
done

# ── interpreter and CUDA path, same rules as run_phase1.sh ──────────────────
for candidate in "${BRANCH_A_VENV:-}" "$HOME/.venvs/branch-a-gpu" "$HOME/.venvs/stock-predictor-gpu"; do
  [[ -n "$candidate" && -x "$candidate/bin/python" ]] && { PYTHON="$candidate/bin/python"; break; }
done
[[ -n "${PYTHON:-}" ]] || { echo "No GPU virtualenv found; set BRANCH_A_VENV." >&2; exit 1; }

NVIDIA_DIR="$("$PYTHON" -c 'import nvidia, os; print(os.path.dirname(nvidia.__file__))' 2>/dev/null || true)"
if [[ -n "$NVIDIA_DIR" && -d "$NVIDIA_DIR" ]]; then
  export LD_LIBRARY_PATH="$(find "$NVIDIA_DIR" -name lib -type d | tr '\n' ':')/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
fi
# INFO logs only; the rendezvous chatter during a long run is pure noise.
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-1}"

for name in BRANCH_A_MYSQL_HOST BRANCH_A_MYSQL_DATABASE BRANCH_A_MYSQL_USER BRANCH_A_MYSQL_PASSWORD; do
  [[ -n "${!name:-}" ]] || { echo "missing environment variable: $name" >&2; exit 1; }
done

ARTIFACTS="artifacts/$EXPERIMENT"
LOGS="$ARTIFACTS/logs"
mkdir -p "$LOGS"

GPU_COUNT="$("$PYTHON" -c 'import tensorflow as tf; print(len(tf.config.list_physical_devices("GPU")))' 2>/dev/null || echo 0)"
echo "experiment $EXPERIMENT   python $PYTHON   GPUs $GPU_COUNT"
[[ "$GPU_COUNT" == "0" ]] && echo "warning: no GPU visible - a full run on CPU will take days" >&2

# ── symbol list ─────────────────────────────────────────────────────────────
resolve_symbols() {
  if [[ -n "$SYMBOLS" ]]; then echo "$SYMBOLS"; return; fi
  "$PYTHON" - <<'PYTHON_SCRIPT' "$LIMIT"
import sys
from app.plan_full_run import connect, list_symbols
limit = int(sys.argv[1]) if len(sys.argv) > 1 else 0
connection = connect()
try:
    print(",".join(list_symbols(connection, limit)))
finally:
    connection.close()
PYTHON_SCRIPT
}

run_estimate() {
  "$PYTHON" -m app.plan_full_run \
    ${SYMBOLS:+--symbols "$SYMBOLS"} ${LIMIT:+--limit "$LIMIT"} \
    --timeframes "$TIMEFRAMES" ${SINCE:+--since "$SINCE"} \
    --output "$ARTIFACTS/plan.json"
}

run_build() {
  run_estimate
  if [[ "$ASSUME_YES" != "1" ]]; then
    echo
    read -r -p "Proceed with the build? [y/N] " reply
    [[ "$reply" =~ ^[Yy]$ ]] || { echo "aborted"; exit 0; }
  fi

  local list; list="$(resolve_symbols)"
  local total; total=$(awk -F, '{print NF}' <<<"$list")
  local index=0

  # One symbol per invocation rather than one call with 500 tables: a failure
  # then costs one symbol, the log is per-symbol, and progress survives a
  # crash because each symbol's state file is committed independently.
  IFS=',' read -ra items <<<"$list"
  for symbol in "${items[@]}"; do
    index=$((index + 1))
    printf '[%d/%d] %s\n' "$index" "$total" "$symbol"
    if ! "$PYTHON" -m app.phase1_tfrecord_builder \
        --tables "$symbol" --timeframes "$TIMEFRAMES" \
        --experiment "$EXPERIMENT" --k "$K" \
        >>"$LOGS/build-$symbol.log" 2>&1; then
      echo "    FAILED - see $LOGS/build-$symbol.log" >&2
      continue      # a bad symbol must not stop the other 499
    fi
    du -sh "$ARTIFACTS/tfrecords" 2>/dev/null | awk '{print "    dataset size: " $1}'
  done

  "$PYTHON" -m app.phase1_diagnostics --experiment "$EXPERIMENT" --timeframes "$TIMEFRAMES"
}

run_train() {
  IFS=',' read -ra frames <<<"$TIMEFRAMES"
  for timeframe in "${frames[@]}"; do
    echo "=== training $timeframe ==="
    # Resumable: a completed timeframe exits immediately, so re-running after
    # an interruption continues rather than retraining what is already done.
    "$PYTHON" -m app.phase1_training \
      --experiment "$EXPERIMENT" --timeframe "$timeframe" \
      --epochs "$EPOCHS" --batch-size "$BATCH" \
      2>&1 | tee "$LOGS/train-$timeframe.log" || echo "  $timeframe failed - continuing" >&2
  done
}

case "$COMMAND" in
  estimate) run_estimate ;;
  build) run_build ;;
  train) run_train ;;
  all) run_build; run_train ;;
  *) echo "unknown command: $COMMAND (estimate, build, train, all)" >&2; exit 1 ;;
esac
