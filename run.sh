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
npm run build --prefix "$frontend_dir"
exec python3 -m http.server "${MICROCOGNITION_PORT:-8100}" --bind 127.0.0.1 --directory "$frontend_dir/dist"
