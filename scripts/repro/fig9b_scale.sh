#!/usr/bin/env bash
# Fig. 9(b): scalability on simulated Clos topologies, 256 -> 16,384 GPUs.
#
# Fourteen cases (7 scales x 256 KB and 16 MB). SyCCL times out at these scales,
# as reported in the paper, so no syccl-solve pass is attempted. See README 8.1.
#   ./scripts/repro/fig9b_scale.sh --quick   # 1 case at 256 GPUs (256 KB)

USAGE="usage: fig9b_scale.sh [--quick]"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"
parse_flags "$@"

require_agent
require_model
require_uv
require_flow_sim
require_syccl
build_search_args

HOSTS=(16 32 64 128 256 512 1024)
# --quick stays at the smallest scale: SyCCL re-simulation at 1,024+ GPUs writes a
# multi-hundred-MB translated schedule and does not outlast a review slot.
[[ "$QUICK" == 1 ]] && HOSTS=(16)
SIZES=(262144 16777216)
# 16 MB needs a large flow-sim expansion at these scales; keep the quick pass on
# the small payload so a feasibility check takes minutes, not hours.
[[ "$QUICK" == 1 ]] && SIZES=(262144)

cases=()
for hosts in "${HOSTS[@]}"; do
  for size in "${SIZES[@]}"; do
    cases+=("${hosts}hosts-$((hosts * 16))gpu-allgather-${size}B")
  done
done

log "Fig. 9(b): ${#cases[@]} cases across ${#HOSTS[@]} scales"
ensure_bundle v100_dgx2_clos_scale fig9b "${cases[@]}"
run_search
run_select
run_nccl_baseline
run_resim
assert_success "Fig. 9(b)"
run_report
collect_results fig9b_scale

log "done: $LLM_CCL_RESULTS/fig9b_scale${LLM_CCL_LAUNCH_SUFFIX:-}.csv"
