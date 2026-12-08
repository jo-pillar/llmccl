#!/usr/bin/env bash
set -euo pipefail

repo_root="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
if [[ -x "$repo_root/.artifact-tools/bin/uv" ]]; then
  export PATH="$repo_root/.artifact-tools/bin:$PATH"
fi
exec "$repo_root/agent/.venv/bin/python" "$repo_root/agent/scripts/llm-ccl/run.py" "$@"
