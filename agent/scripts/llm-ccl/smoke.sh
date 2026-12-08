#!/usr/bin/env bash
set -euo pipefail

repo_root="$(CDPATH= cd -- "$(dirname -- "$0")/../../.." && pwd)"
"$repo_root/llm-ccl.sh" projects
"$repo_root/llm-ccl.sh" prepare v100_dgx2_clos_smoke \
  --case 4hosts-64gpu-allgather-1024B \
  --launch-id "smoke-$(date -u +%Y%m%d-%H%M%S)-$$"
