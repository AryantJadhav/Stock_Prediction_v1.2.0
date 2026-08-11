#!/usr/bin/env bash
# Move the Branch A image to another PC.
#
# Two ways across, and the choice is about whether the machines share a network:
#
#   save/load  - writes one .tar.gz you copy by USB, scp, or a shared drive.
#                No registry, no account, no internet. Slowest to transfer
#                (the image is several GB) but it always works.
#   push/pull  - via Docker Hub or any registry. Faster to repeat, and the
#                second PC gets updates with one command. Needs an account and
#                a repository you can write to.
#
# Usage:
#   ./ship_image.sh save                        -> branch-a-<tag>.tar.gz
#   ./ship_image.sh load branch-a-latest.tar.gz
#   ./ship_image.sh push gauri/branch-a:1.0
#   ./ship_image.sh pull gauri/branch-a:1.0
#   ./ship_image.sh verify                      -> is the local image sound?

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${BRANCH_A_IMAGE:-branch-a:latest}"

command -v docker >/dev/null || { echo "docker is not on PATH" >&2; exit 1; }

case "${1:-}" in

save)
  docker image inspect "$IMAGE" >/dev/null 2>&1 || {
    echo "no local image $IMAGE -- build it first:  docker build -t $IMAGE $HERE" >&2
    exit 1
  }
  output="${2:-$HERE/branch-a-${IMAGE##*:}.tar.gz}"
  size="$(docker image inspect "$IMAGE" --format '{{.Size}}')"
  echo "exporting $IMAGE ($(( size / 1024 / 1024 )) MB uncompressed) -> $output"
  echo "this takes a few minutes; gzip is the slow part"
  # Piped rather than `docker save -o` then gzip, to avoid needing twice the
  # disk space for a file that is mostly CUDA libraries.
  docker save "$IMAGE" | gzip -1 > "$output"
  echo ""
  echo "wrote $output ($(du -h "$output" | cut -f1))"
  echo ""
  echo "Copy to the other PC along with these small files:"
  echo "  run_docker.sh  ship_image.sh  .env.example  DOCKER.md"
  echo "Then there:  ./ship_image.sh load $(basename "$output")"
  ;;

load)
  archive="${2:-}"
  [[ -n "$archive" && -f "$archive" ]] || { echo "usage: ./ship_image.sh load <file.tar.gz>" >&2; exit 1; }
  echo "importing $archive ..."
  gunzip -c "$archive" | docker load
  echo ""
  echo "Next:  cp .env.example .env   # fill in the MySQL address for THIS machine"
  echo "       ./run_docker.sh preflight"
  ;;

push)
  target="${2:-}"
  [[ -n "$target" ]] || { echo "usage: ./ship_image.sh push <user>/<repo>:<tag>" >&2; exit 1; }
  # Tag rather than rename: the local `branch-a:latest` stays valid, so the
  # scripts keep working without every one of them learning the registry name.
  docker tag "$IMAGE" "$target"
  docker push "$target"
  echo ""
  echo "On the other PC:  ./ship_image.sh pull $target"
  ;;

pull)
  target="${2:-}"
  [[ -n "$target" ]] || { echo "usage: ./ship_image.sh pull <user>/<repo>:<tag>" >&2; exit 1; }
  docker pull "$target"
  # Retagged to the local name the scripts expect, so nothing downstream needs
  # to know where the image came from.
  docker tag "$target" "$IMAGE"
  echo ""
  echo "tagged as $IMAGE"
  echo "Next:  cp .env.example .env && ./run_docker.sh preflight"
  ;;

verify)
  docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "no local image $IMAGE" >&2; exit 1; }
  echo "image:   $IMAGE"
  docker image inspect "$IMAGE" --format 'id:      {{.Id}}
created: {{.Created}}
size:    {{.Size}} bytes'
  echo ""
  echo "-- source baked in --"
  docker run --rm "$IMAGE" python -c "
import app, pathlib
files = sorted(p.name for p in pathlib.Path(app.__file__).parent.glob('*.py'))
print(len(files), 'modules:', ', '.join(files))"
  echo ""
  echo "-- imports --"
  # Import-only, no GPU and no MySQL, so this works on any machine and isolates
  # 'is the image sound' from 'is this machine wired up'.
  docker run --rm "$IMAGE" python -c "
import importlib
for name in ['app.tactical_features', 'app.tfrecord_builder',
             'app.phase1_tfrecord_builder', 'app.phase1_training',
             'app.phase1_predict', 'app.preflight']:
    importlib.import_module(name); print('  ok', name)"
  echo ""
  echo "Image is sound. Run './run_docker.sh preflight' to check THIS machine."
  ;;

*)
  echo "usage: ./ship_image.sh {save|load|push|pull|verify} [args]" >&2
  exit 1 ;;
esac
