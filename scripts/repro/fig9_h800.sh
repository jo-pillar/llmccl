#!/usr/bin/env bash
# Fig. 9(c)(d): 256-GPU H800 schedule performance at the paper's time budgets.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

USAGE="usage: fig9_h800.sh [--suffix SUFFIX]"
case "${1:-}" in
  -h|--help) printf '%s\n' "$USAGE"; exit 0 ;;
  --suffix)
    [[ $# == 2 && -n "$2" ]] || die "$USAGE"
    LLM_CCL_LAUNCH_SUFFIX="$2"
    ;;
  '') [[ $# == 0 ]] || die "$USAGE" ;;
  *) die "$USAGE" ;;
esac
suffix="${LLM_CCL_LAUNCH_SUFFIX:-}"
[[ "$suffix" =~ ^[A-Za-z0-9._-]*$ ]] || die "suffix may contain only letters, numbers, dots, underscores and dashes"

require_agent
require_uv
require_model
require_flow_sim
require_syccl
"$LLM_CCL_FLOW_SIM_BIN" translate-sketch --help >/dev/null \
  || die "build FlowSim-rs from this checkout for translate-sketch"
nccl_help="$("$LLM_CCL_SYNTHESIZE_BIN" ncclsim --help)" \
  || die "could not run SyCCL ncclsim"
[[ "$nccl_help" == *--summary-only* ]] \
  || die "build SyCCL from this checkout for ncclsim --summary-only"
export UV_FROZEN=1

# SimpleTES requires a candidate limit. Set it high enough for the two-hour
# wall-clock deadline to be the practical limit, even on a fast endpoint.
LLM_CCL_SEARCH_TIMEOUT=7200
LLM_CCL_MAX_GENERATIONS=1000000
LLM_CCL_K_CANDIDATES=4
build_search_args

sizes=(1024 4096 16384 65536 262144 1048576 4194304 16777216 67108864 268435456 1073741824)
cases=()
for size in "${sizes[@]}"; do
  cases+=(--case "32hosts-256gpu-allgather-${size}B" --case "32hosts-256gpu-alltoall-${size}B")
done

launch="fig9-h800$suffix"
B="$LLM_CCL_RUN_ROOT/h800_multirail/$launch"
[[ ! -e "$B" ]] || die "$B already exists; use --suffix to start a separate run"

log "Fig. 9(c)(d): 22 H800 cases; search limit 7200 seconds per case"
"$PIPELINE" prepare h800_multirail --bundle-root "$LLM_CCL_RUN_ROOT" \
  --launch-id "$launch" "${cases[@]}"
run_search
run_select
run_resim
run_report
assert_success "Fig. 9(c)(d)"

# Use the shipped multirail settings with the paper's 10-hour solver limit.
LLM_CCL_RESULTS="$B" LLM_CCL_SOLVE_TEMPLATE= LLM_CCL_SKIP_SYCCL_SOLVE=0 \
  LLM_CCL_SYCCL_TIMEOUT=36000 run_syccl_solve
run_report

"$(python_bin)" "$SCRIPT_DIR/fig9_h800_results.py" "$B" \
  --synthesize-bin "$LLM_CCL_SYNTHESIZE_BIN" \
  --flow-sim-bin "$LLM_CCL_FLOW_SIM_BIN" \
  --timeout "$LLM_CCL_BASELINE_TIMEOUT" \
  --output "$LLM_CCL_RESULTS/fig9_h800$suffix.csv" \
  --plot "$LLM_CCL_RESULTS/fig9_h800$suffix.png"
