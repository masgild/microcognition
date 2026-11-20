#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
frontend_dir="$project_dir/microcognition/frontend"
if ! command -v npm >/dev/null; then
  echo "Install Node.js 22 or newer, then run ./run.sh again."
  exit 1
fi
if [ ! -d "$frontend_dir/node_modules" ]; then
  npm ci --prefix "$frontend_dir"
fi
cd "$project_dir"
if [[ "${1:-}" != "--native" ]]; then
  npm run build --prefix "$frontend_dir"
  exec python3 -m http.server "${MICROCOGNITION_PORT:-8100}" --bind 127.0.0.1 --directory "$frontend_dir/dist"
fi
if [[ ! -x .cache/backend-env/bin/python || ! -f .cache/models/tinybert/onnx/model_quint8_avx2.onnx || ! -f .cache/models/qwen2.5-0.5b-instruct-q4_k_m.gguf || ! -f .cache/models/potion/model.safetensors ]]; then
  microcognition/scripts/setup_local.sh
fi
npm run build --prefix "$frontend_dir"
cd microcognition
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1
exec ../.cache/backend-env/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port "${MICROCOGNITION_PORT:-8100}"
