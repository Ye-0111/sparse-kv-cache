#!/usr/bin/env bash
set -euo pipefail

if [[ $# -eq 0 ]]; then
  echo "Usage: $0 <command> [args...]" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
MODELS_ROOT="${MODELS_ROOT:-/home/cics/zmy/models}"
IMAGE="${DCU_DOCKER_IMAGE:-k100-study-migraphx:5.1.0-dtk25.04.2-v1}"

mkdir -p "$PROJECT_ROOT/logs/hylog" "$PROJECT_ROOT/logs/matplotlib" "$PROJECT_ROOT/results"

exec docker run --rm --init \
  --user "0:$(id -g)" \
  --group-add 44 \
  --group-add 109 \
  --device=/dev/kfd \
  --device=/dev/dri \
  --security-opt seccomp=unconfined \
  --security-opt apparmor=unconfined \
  --cap-add SYS_PTRACE \
  --ipc=host \
  --shm-size=16g \
  --ulimit memlock=-1 \
  -v /opt/hyhal:/opt/hyhal:ro \
  -v /usr/local/hyhal:/usr/local/hyhal:ro \
  -v "$PROJECT_ROOT:/workspace" \
  -w /workspace \
  -v "$MODELS_ROOT:/models" \
  -v "$PROJECT_ROOT/logs/hylog:/var/log/hylog" \
  -e LD_PRELOAD= \
  -e LD_LIBRARY_PATH=/opt/hyhal/lib:/opt/dtk/lib:/opt/dtk/hip/lib:/opt/dtk/llvm/lib:/opt/dtk/lib64:/usr/local/lib \
  -e PYTHONPATH=/workspace/src \
  -e HOME=/workspace/logs \
  -e MPLCONFIGDIR=/workspace/logs/matplotlib \
  -e TOKENIZERS_PARALLELISM=false \
  -e HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" \
  -e TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}" \
  --entrypoint /bin/bash \
  "$IMAGE" \
  -c 'umask 0002; exec "$@"' -- "$@"
