#!/usr/bin/env bash
# Run a Branch A stage inside the container, identically on either machine.
#
# The point of this wrapper is that the same command produces the same result on
# the laptop and the second PC. Everything that differs between them -- GPU
# passthrough, the MySQL address, where artifacts live -- is resolved here, once,
# rather than being remembered differently in two places.
#
# Usage:
#   ./run_docker.sh preflight                     # check the wiring FIRST
#   ./run_docker.sh preflight --table AXISBANK --timeframe 15m
#   ./run_docker.sh build --tables AXISBANK --timeframes 15m --experiment phase1
#   ./run_docker.sh diag  --timeframes 15m --experiment phase1
#   ./run_docker.sh train --timeframe 15m --experiment phase1 --epochs 20
#   ./run_docker.sh test
#   ./run_docker.sh shell
#
# Flags (before the command):
#   --dev     bind-mount ./app over the baked-in copy, so host edits take effect
#             without a rebuild. Convenient locally; never use it on the second
#             PC, where the whole point is that the image is self-contained.
#   --cpu     drop --gpus all. For checking wiring on a machine without an
#             NVIDIA GPU. Never use it for a real training run.
#
# Configuration comes from branch-a/.env if present (see .env.example).
# Anything already exported in the shell wins over .env.

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

IMAGE="${BRANCH_A_IMAGE:-branch-a:latest}"

# .env is sourced without overwriting anything already exported, so a one-off
#   BRANCH_A_MYSQL_HOST=1.2.3.4 ./run_docker.sh preflight
# works as expected instead of being silently overridden by the file.
if [[ -f "$HERE/.env" ]]; then
  while IFS= read -r line || [[ -n "$line" ]]; do
    # Only KEY=VALUE lines with a valid shell identifier are honoured. Anything
    # else is skipped rather than eval'd -- a .env is a config file, not a
    # script, and treating it as one is how a stray line becomes a command.
    [[ "$line" =~ ^[[:space:]]*([A-Za-z_][A-Za-z0-9_]*)[[:space:]]*=(.*)$ ]] || continue
    key="${BASH_REMATCH[1]}"
    value="${BASH_REMATCH[2]}"
    # Already exported in the shell? That wins, so a one-off
    #   BRANCH_A_MYSQL_HOST=1.2.3.4 ./run_docker.sh preflight
    # is not silently overridden by the file.
    [[ -n "${!key:-}" ]] && continue
    # Strip one layer of surrounding quotes, which people add out of habit and
    # which would otherwise become part of the password.
    [[ "$value" =~ ^\"(.*)\"$ || "$value" =~ ^\'(.*)\'$ ]] && value="${BASH_REMATCH[1]}"
    export "$key=$value"
  done < "$HERE/.env"
fi

DEV=0
GPU=1
while [[ "${1:-}" == --* ]]; do
  case "$1" in
    --dev) DEV=1; shift ;;
    --cpu) GPU=0; shift ;;
    *) break ;;
  esac
done

# Artifacts default to the repo folder, which is what makes results visible in
# your normal file browser after the container exits. On WSL that means NTFS
# through a mount, which is by some margin the slowest part of a dataset build;
# pointing ARTIFACTS_DIR at a native Linux path is a large speedup for no
# behavioural change. `preflight` measures this and says so.
ARTIFACTS_DIR="${ARTIFACTS_DIR:-$HERE/artifacts}"
mkdir -p "$ARTIFACTS_DIR"

COMMAND="${1:-preflight}"; shift || true

# MySQL variables are required for everything except a plain shell or a unit
# test run -- those two are useful precisely when the database is not yet set up.
case "$COMMAND" in
  shell|test|gpu) ;;
  *)
    missing=()
    for name in BRANCH_A_MYSQL_HOST BRANCH_A_MYSQL_DATABASE BRANCH_A_MYSQL_USER BRANCH_A_MYSQL_PASSWORD; do
      [[ -n "${!name:-}" ]] || missing+=("$name")
    done
    if (( ${#missing[@]} )); then
      echo "missing environment variable(s): ${missing[*]}" >&2
      echo "" >&2
      echo "Copy .env.example to .env and fill it in:" >&2
      echo "  cp $HERE/.env.example $HERE/.env" >&2
      exit 1
    fi ;;
esac

docker image inspect "$IMAGE" >/dev/null 2>&1 || {
  echo "image $IMAGE not found locally -- building it"
  docker build -t "$IMAGE" "$HERE"
}

COMMON=(
  --rm -it
  --shm-size=2g
  # Artifacts are bind-mounted so everything a run produces lands in a normal
  # folder on this machine and survives the container exiting. Without this,
  # --rm deletes the results along with the container.
  -v "$ARTIFACTS_DIR:/branch-a/artifacts"
  -e BRANCH_A_MYSQL_HOST -e BRANCH_A_MYSQL_PORT -e BRANCH_A_MYSQL_DATABASE
  -e BRANCH_A_MYSQL_USER -e BRANCH_A_MYSQL_PASSWORD
  -e TF_CPP_MIN_LOG_LEVEL=1
  -w /branch-a
)

(( GPU )) && COMMON+=( --gpus all )

# --network host lets the container reach a MySQL that the host can reach at the
# same address. It is a Linux-only flag: on Docker Desktop for Windows/Mac it is
# accepted but does not do what it says, and host.docker.internal is the right
# answer there instead. Detected rather than assumed, because getting this wrong
# produces a connection timeout that looks like a firewall problem.
if [[ "$(uname -s)" == "Linux" ]] && ! grep -qi microsoft /proc/version 2>/dev/null; then
  COMMON+=( --network host )
else
  COMMON+=( --add-host=host.docker.internal:host-gateway )
fi

# --dev shadows the baked-in source with the working copy. Only ./app, not the
# whole folder: mounting all of /branch-a would also cover /branch-a/artifacts
# and undo the artifacts mount.
(( DEV )) && COMMON+=( -v "$HERE/app:/branch-a/app" -v "$HERE/tests:/branch-a/tests" )

case "$COMMAND" in
  preflight) exec docker run "${COMMON[@]}" "$IMAGE" python -m app.preflight "$@" ;;
  build)     exec docker run "${COMMON[@]}" "$IMAGE" python -m app.phase1_tfrecord_builder "$@" ;;
  diag)      exec docker run "${COMMON[@]}" "$IMAGE" python -m app.phase1_diagnostics "$@" ;;
  train)     exec docker run "${COMMON[@]}" "$IMAGE" python -m app.phase1_training "$@" ;;
  predict)   exec docker run "${COMMON[@]}" "$IMAGE" python -m app.phase1_predict "$@" ;;
  test)      exec docker run "${COMMON[@]}" "$IMAGE" python -m pytest tests/ -q ;;
  gpu)       exec docker run "${COMMON[@]}" "$IMAGE" \
               python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))" ;;
  shell)     exec docker run "${COMMON[@]}" "$IMAGE" bash ;;
  *) echo "unknown command: $COMMAND" >&2
     echo "expected: preflight, build, diag, train, predict, test, gpu, shell" >&2
     exit 1 ;;
esac
