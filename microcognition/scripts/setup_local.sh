#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$project_dir"
env_dir="$project_dir/.cache/backend-env"
if command -v uv >/dev/null; then
  if [[ ! -x "$env_dir/bin/python" ]]; then uv venv --python 3.11 "$env_dir"; fi
  uv pip install --python "$env_dir/bin/python" -r microcognition/requirements.txt
else
  if [[ ! -x "$env_dir/bin/python" ]]; then python3 -m venv "$env_dir"; fi
  "$env_dir/bin/python" -m pip install -r microcognition/requirements.txt
fi
"$env_dir/bin/python" microcognition/scripts/setup_models.py "$@"
