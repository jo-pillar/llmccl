#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Run the core LLM-CCL ablation set A0/A2/A4/A5.

Variants:
  A0 baseline       full LLM-CCL
  A2 no_profile    disable flow-sim profile data in LLM feedback
  A4 full_history  auto-accept every elite winner and keep full history
  A5 no_reflection disable reflection summaries

Usage:
  scripts/llm-ccl/run_ablation_0245.sh \
    --model hosted_vllm/deepseek-ai/DeepSeek-V4-Flash \
    --api-base http://127.0.0.1:8000/v1 \
    --tag pilot \
    --repeats 3

Useful options:
  --project NAME             Experiment project (default: v100_dgx2_clos)
  --tag NAME                 Launch-id prefix (default: ablation0245)
  --repeats N                Independent repeats per variant (default: 3)
  --case CASE_ID             Restrict to one case; may be repeated
  --bundle-root PATH         Bundle root forwarded to run.py
  --max-generations N        Forwarded to run.py (default comes from run.py)
  --k-candidates N           Forwarded to run.py
  --jobs N                   Forwarded to run.py
  --eval-concurrency N       Forwarded to run.py
  --gen-concurrency N        Forwarded to run.py
  --search-timeout SECONDS   Forwarded to run.py
  --resim-timeout SECONDS    Forwarded to run.py
  --flow-sim-bin PATH        Forwarded to run.py
  --max-tokens N             Forwarded to run.py
  --api-key KEY              Forwarded to run.py
  --with-syccl-solve         Forwarded to run.py
  --syccl-config-template P  Forwarded to run.py
  --syccl-jobs N             Forwarded to run.py
  --syccl-threads N          Forwarded to run.py
  --syccl-timeout SECONDS    Forwarded to run.py
  --python CMD               Python launcher (default: .venv/bin/python, else uv run python)
  --dry-run                  Print commands without executing
  --help                     Show this help
  --                         Pass all remaining args directly to run.py run

Launch-id format:
  <tag>_<variant>_s<repeat>

EOF
}

PROJECT="v100_dgx2_clos"
TAG="ablation0245"
REPEATS=3
MODEL="${MODEL:-}"
API_BASE="${API_BASE:-}"
PYTHON_CMD_RAW="${PYTHON_CMD:-}"
DRY_RUN=0
COMMON_ARGS=()
EXTRA_ARGS=()

while (($#)); do
  case "$1" in
    --project)
      PROJECT="$2"
      shift 2
      ;;
    --tag)
      TAG="$2"
      shift 2
      ;;
    --repeats)
      REPEATS="$2"
      shift 2
      ;;
    --model)
      MODEL="$2"
      shift 2
      ;;
    --api-base)
      API_BASE="$2"
      shift 2
      ;;
    --api-key|--bundle-root|--case|--max-generations|--k-candidates|--jobs|\
    --eval-concurrency|--gen-concurrency|--search-timeout|--resim-timeout|\
    --flow-sim-bin|--max-tokens|--syccl-config-template|--syccl-jobs|\
    --syccl-threads|--syccl-timeout)
      COMMON_ARGS+=("$1" "$2")
      shift 2
      ;;
    --with-syccl-solve)
      COMMON_ARGS+=("$1")
      shift
      ;;
    --python)
      PYTHON_CMD_RAW="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    --)
      shift
      EXTRA_ARGS+=("$@")
      break
      ;;
    *)
      echo "Unknown option: $1" >&2
      echo >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "$MODEL" ]]; then
  echo "Missing required --model (or MODEL env var)." >&2
  exit 2
fi

if ! [[ "$REPEATS" =~ ^[0-9]+$ ]] || (( REPEATS <= 0 )); then
  echo "--repeats must be a positive integer, got: $REPEATS" >&2
  exit 2
fi

PYTHON_CMD=()
if [[ -n "$PYTHON_CMD_RAW" ]]; then
  # shellcheck disable=SC2206
  PYTHON_CMD=($PYTHON_CMD_RAW)
elif [[ -x ".venv/bin/python" ]]; then
  PYTHON_CMD=(".venv/bin/python")
else
  PYTHON_CMD=("uv" "run" "python")
fi

run_one() {
  local variant="$1"
  local repeat="$2"
  shift 2

  local launch_id="${TAG}_${variant}_s${repeat}"
  local cmd=(
    "${PYTHON_CMD[@]}"
    "scripts/llm-ccl/run.py"
    "run"
    "$PROJECT"
    "--launch-id"
    "$launch_id"
    "--model"
    "$MODEL"
  )

  if [[ -n "$API_BASE" ]]; then
    cmd+=("--api-base" "$API_BASE")
  fi

  cmd+=("${COMMON_ARGS[@]}")
  cmd+=("$@")
  cmd+=("${EXTRA_ARGS[@]}")

  if (( DRY_RUN )); then
    printf '%q ' "${cmd[@]}"
    printf '\n'
  else
    printf '[ablation0245] running %s repeat %s\n' "$variant" "$repeat"
    printf '[ablation0245] launch-id: %s\n' "$launch_id"
    "${cmd[@]}"
  fi
}

for repeat in $(seq 1 "$REPEATS"); do
  run_one "a0_baseline" "$repeat"
  run_one "a2_no_profile" "$repeat" "--disable-profile-data"
  run_one "a4_full_history" "$repeat" "--ablation-full-history"
  run_one "a5_no_reflection" "$repeat" "--disable-reflection"
done
