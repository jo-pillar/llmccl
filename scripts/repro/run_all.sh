#!/usr/bin/env bash
# Run the H800 case study and supplemental simulations.
#
#   ./scripts/repro/run_all.sh --quick     # fewer cases, but still hours: each
#                                          # search keeps its own 2 h budget
#   ./scripts/repro/run_all.sh             # paper setting; days
#
# Stages can be skipped: SKIP="fig9a fig11b" ./scripts/repro/run_all.sh
# Set LLM_CCL_BACKBONES to enable Fig. 12.

USAGE="usage: run_all.sh [--quick]   (SKIP='fig9_h800 fig10' to skip stages)"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"
parse_flags "$@"

SKIP_LIST=" ${SKIP:-} "
if [[ "$QUICK" == 1 ]]; then
  warn "--quick runs supplemental experiments; use fig9_h800.sh for Fig. 9(c)(d)"
  SKIP_LIST+=" fig9_h800 fig9c fig11a "
fi
skipped() { [[ "$SKIP_LIST" == *" $1 "* ]]; }

run_stage_script() {
  local script="$1"
  if [[ "$QUICK" == 1 ]]; then "$script" --quick; else "$script"; fi
}

require_agent
require_model
require_uv
require_flow_sim
require_syccl
build_search_args
mkdir -p "$LLM_CCL_RESULTS"

started=$(date +%s)
step() {
  log "[$(( $(date +%s) - started ))s] $*"
}

if ! skipped fig9_h800; then
  step "Fig. 9(c)(d): H800 AllGather/AllToAll"
  "$SCRIPT_DIR/fig9_h800.sh"
fi

if ! skipped fig9b; then
  step "Fig. 10(b): scalability"
  run_stage_script "$SCRIPT_DIR/fig9b_scale.sh"
fi

if ! skipped fig9a; then
  step "Fig. 10(a): stability"
  run_stage_script "$SCRIPT_DIR/fig9a_stability.sh"
fi

if skipped fig9c; then
  warn "Fig. 10(c) skipped (SKIP=fig9c)"
elif [[ "${LLM_CCL_SKIP_SYCCL_SOLVE:-0}" == "1" ]]; then
  warn "Fig. 10(c) skipped: time-to-beat needs the SyCCL baseline (LLM_CCL_SKIP_SYCCL_SOLVE=1)"
else
  step "Fig. 10(c): time to target (FlowSim proxy)"
  run_stage_script "$SCRIPT_DIR/fig9c_time_to_beat.sh"
fi

if ! skipped fig11b; then
  step "Fig. 13(b): component ablation"
  run_stage_script "$SCRIPT_DIR/fig11b_ablation.sh"
fi

if ! skipped fig11a; then
  step "Fig. 13(a): best-score updates"
  "$SCRIPT_DIR/fig11a_iterative.sh"
fi

if skipped fig10; then
  warn "Fig. 12 skipped (SKIP=fig10)"
elif [[ -n "${LLM_CCL_BACKBONES:-}" ]]; then
  step "Fig. 12: backbone sensitivity"
  run_stage_script "$SCRIPT_DIR/fig10_backbone.sh"
else
  warn "Fig. 12 skipped (set LLM_CCL_BACKBONES to enable it)"
fi

step "done in $(( $(date +%s) - started ))s"
log "results in $LLM_CCL_RESULTS"
ls -1 "$LLM_CCL_RESULTS" 2>/dev/null || true
