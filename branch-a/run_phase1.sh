#!/usr/bin/env bash
# Branch A Phase 1 runner — build, diagnose, train. WSL/Linux only.
#
# Deliberately a shell script, not PowerShell: the existing .ps1 runners activate
# .venv-tf312, which is a WINDOWS virtualenv. Its interpreter and compiled
# wheels cannot load under WSL, and pointing WSL at it produces confusing import
# errors rather than a clean failure. This script refuses to use it at all.
#
# Usage:
#   ./run_phase1.sh build --tables TRIVENI --max-rows 100000 --experiment branch_a_phase1_test
#   ./run_phase1.sh diag  --experiment branch_a_phase1_test
#   ./run_phase1.sh train --timeframe 15m --experiment branch_a_phase1_test
#
# Any flag not recognised here is forwarded verbatim to the Python module, so
# --max-rows, --k, --cost-floor, --window-size, --epochs and --batch-size all
# work without this script needing to know about them.
#
# Environment:
#   BRANCH_A_MYSQL_HOST / _PORT / _DATABASE / _USER / _PASSWORD
#   BRANCH_A_VENV   optional override for the GPU virtualenv path

set -euo pipefail

EXPERIMENT="${EXPERIMENT:-branch_a_phase1}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

# Use the existing WSL GPU environment. Candidates are tried in order and the
# first that exists wins; BRANCH_A_VENV overrides all of them.
#
# There is deliberately NO fallback to system python3. A silent fallback is the
# worst outcome available here: the run would proceed on CPU-only TensorFlow,
# take many hours, and look like a slow GPU rather than a misconfiguration.
# Failing loudly costs seconds; failing silently costs a night.
CANDIDATE_VENVS=(
  "${BRANCH_A_VENV:-}"
  "$HOME/.venvs/branch-a-gpu"
  "$HOME/.venvs/stock-predictor-gpu"
)

PYTHON=""
for candidate in "${CANDIDATE_VENVS[@]}"; do
  [[ -n "$candidate" ]] || continue
  if [[ -x "$candidate/bin/python" ]]; then
    VENV="$candidate"
    PYTHON="$candidate/bin/python"
    break
  fi
done

if [[ -z "$PYTHON" ]]; then
  echo "No WSL GPU Python environment found. Looked for:" >&2
  for candidate in "${CANDIDATE_VENVS[@]}"; do
    [[ -n "$candidate" ]] && echo "  $candidate/bin/python" >&2
  done
  echo "" >&2
  echo "Set BRANCH_A_VENV to the right path, e.g.:" >&2
  echo "  BRANCH_A_VENV=\$HOME/.venvs/branch-a-gpu ./run_phase1.sh ..." >&2
  echo "" >&2
  echo "Not falling back to system python3: that would run TensorFlow on CPU and" >&2
  echo "look like a slow GPU rather than a missing environment." >&2
  exit 1
fi

# .venv-tf312 is a WINDOWS virtualenv. Its interpreter and compiled wheels
# cannot load under WSL, so refuse it explicitly rather than fail on an obscure
# import error deep in the run.
if [[ "$PYTHON" == *".venv-tf312"* ]]; then
  echo "Refusing .venv-tf312: it is a Windows virtualenv and will not work under WSL." >&2
  exit 1
fi

# Put the pip-installed CUDA libraries on the loader path.
#
# tensorflow[and-cuda] ships cuDNN, cuBLAS and friends inside the venv under
# site-packages/nvidia/*/lib, but does NOT add those directories to the dynamic
# loader path. Without this, TensorFlow imports fine, reports "Cannot dlopen
# some GPU libraries", registers zero GPUs and silently runs on CPU -- which
# looks like a hardware problem rather than a path problem.
#
# /usr/lib/wsl/lib holds the WSL driver shim (libcuda.so.1) injected from the
# Windows driver, and must be present too.
NVIDIA_DIR="$("$PYTHON" -c 'import nvidia, os; print(os.path.dirname(nvidia.__file__))' 2>/dev/null || true)"
if [[ -n "$NVIDIA_DIR" && -d "$NVIDIA_DIR" ]]; then
  CUDA_LIBS="$(find "$NVIDIA_DIR" -name lib -type d 2>/dev/null | tr '\n' ':')"
  export LD_LIBRARY_PATH="${CUDA_LIBS}/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
fi

# Confirm the GPU is actually visible before spending time on a build. This is
# cheap and turns a silent CPU run into an upfront warning.
GPU_COUNT="$("$PYTHON" -c 'import tensorflow as tf; print(len(tf.config.list_physical_devices("GPU")))' 2>/dev/null || echo "error")"
if [[ "$GPU_COUNT" == "error" ]]; then
  echo "warning: could not import TensorFlow from $PYTHON" >&2
elif [[ "$GPU_COUNT" == "0" ]]; then
  echo "warning: TensorFlow sees 0 GPUs in $VENV - training will run on CPU" >&2
else
  echo "GPU devices visible: $GPU_COUNT"
fi

# Fail early and clearly rather than deep inside a MySQL driver call.
for name in BRANCH_A_MYSQL_HOST BRANCH_A_MYSQL_DATABASE BRANCH_A_MYSQL_USER BRANCH_A_MYSQL_PASSWORD; do
  if [[ -z "${!name:-}" ]]; then
    echo "missing environment variable: $name" >&2
    exit 1
  fi
done

COMMAND="${1:-all}"; shift || true

TABLES=""
TIMEFRAME=""
TIMEFRAMES="3m,5m,15m,45m,1h,1d"
# Flags are routed to the stage that understands them. Previously everything
# unrecognised went to every stage, so `all --epochs 20` passed --epochs to the
# builder, which rejected it and killed the run before a single window was
# written.
BUILD_EXTRA=()
TRAIN_EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --tables) TABLES="$2"; shift 2 ;;
    --timeframe) TIMEFRAME="$2"; shift 2 ;;
    --timeframes) TIMEFRAMES="$2"; shift 2 ;;
    --experiment) EXPERIMENT="$2"; shift 2 ;;
    # training only
    --epochs|--batch-size|--patience|--head|--learning-rate|--window-size)
      TRAIN_EXTRA+=("$1" "$2"); shift 2 ;;
    --defa) TRAIN_EXTRA+=("$1"); shift ;;
    # build only
    --k|--cost-floor|--sigma-period|--chunk-size|--market-table|--max-rows)
      BUILD_EXTRA+=("$1" "$2"); shift 2 ;;
    *) echo "unknown option: $1" >&2; exit 1 ;;
  esac
done

ARTIFACTS="artifacts/$EXPERIMENT"
mkdir -p "$ARTIFACTS"
echo "experiment: $EXPERIMENT   artifacts: $ARTIFACTS   python: $PYTHON"

# NTFS through a WSL mount is by a wide margin the slowest part of a build --
# the work is small writes of gzip shards, which is the worst case for that
# path. Moving artifacts to the native Linux filesystem typically doubles
# throughput for no behavioural change, so it is worth saying out loud rather
# than leaving as folklore.
case "$(readlink -f "$ARTIFACTS")" in
  /mnt/*) echo "  note: artifacts are on a Windows mount, which is slow for many small writes." >&2
          echo "        For a large build:  ln -s \$HOME/branch-a-artifacts $HERE/artifacts" >&2 ;;
esac

run_build() {
  [[ -n "$TABLES" ]] || { echo "--tables is required for build" >&2; exit 1; }
  # WSL2 has its own network namespace, so "localhost" here is WSL, not Windows.
  # MySQL running on Windows must be reached at the WSL2 default gateway. Caught
  # up front because the failure otherwise appears as a per-symbol "skipped"
  # line that is easy to read past, after which the build reports success.
  if [[ "${BRANCH_A_MYSQL_HOST:-}" == "localhost" || "${BRANCH_A_MYSQL_HOST:-}" == "127.0.0.1" ]]; then
    gateway="$(ip route show default 2>/dev/null | awk '{print $3; exit}')"
    echo "BRANCH_A_MYSQL_HOST is '${BRANCH_A_MYSQL_HOST}', which inside WSL means WSL itself." >&2
    echo "If MySQL runs on Windows, use the gateway address instead:" >&2
    echo "  export BRANCH_A_MYSQL_HOST=${gateway:-<wsl-gateway-ip>}" >&2
    echo "Continuing anyway in case MySQL really is inside WSL." >&2
  fi
  # Re-running is safe and cheap: completed chunks are skipped via build-state.json.
  "$PYTHON" -m app.phase1_tfrecord_builder \
    --tables "$TABLES" --timeframes "$TIMEFRAMES" \
    --experiment "$EXPERIMENT" "${BUILD_EXTRA[@]+"${BUILD_EXTRA[@]}"}"
}

run_diag() {
  "$PYTHON" -m app.phase1_diagnostics \
    --experiment "$EXPERIMENT" --timeframes "$TIMEFRAMES"
}

run_train() {
  # With --timeframe, train that one. Without it, train every timeframe in
  # --timeframes and keep going when one fails: a coarse timeframe with too few
  # bars is an expected outcome, not a reason to abandon the others.
  local frames
  if [[ -n "$TIMEFRAME" ]]; then
    frames=("$TIMEFRAME")
  else
    IFS=',' read -ra frames <<<"$TIMEFRAMES"
  fi

  local trained=() failed=()
  for frame in "${frames[@]}"; do
    echo ""
    echo "=================== training $frame ==================="
    if "$PYTHON" -m app.phase1_training \
        --experiment "$EXPERIMENT" --timeframe "$frame" "${TRAIN_EXTRA[@]+"${TRAIN_EXTRA[@]}"}"; then
      trained+=("$frame")
    else
      echo "  $frame failed (usually too few bars) - continuing" >&2
      failed+=("$frame")
    fi
  done

  echo ""
  echo "trained: ${trained[*]:-none}"
  [[ ${#failed[@]} -gt 0 ]] && echo "failed:  ${failed[*]}"
  echo "reports: artifacts/$EXPERIMENT/models/*-report.json"
}

case "$COMMAND" in
  build) run_build ;;
  diag|diagnostics) run_diag ;;
  train) run_train ;;
  # Diagnostics run BEFORE training on purpose: the majority-class baseline is
  # what makes the training result interpretable, and reading it afterwards is
  # how a useless model gets mistaken for a working one.
  all) run_build; run_diag; run_train ;;
  *) echo "unknown command: $COMMAND (expected build, diag, train or all)" >&2; exit 1 ;;
esac
