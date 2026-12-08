#!/usr/bin/env bash
# Fig. 11(b): component ablation at 1 KB, 16 MB and 1 GB on 256-GPU H800.
#
# Five variants, one flag each:
#   full          (none)
#   no-profile    --disable-profile-data
#   score-only    --ablation-score-only-feedback
#   no-curation   --ablation-full-history
#   no-reflection --disable-reflection
# See README 8.6.
#   ./scripts/repro/fig11b_ablation.sh --quick   # 16 MB and 1 GB

USAGE="usage: fig11b_ablation.sh [--quick]"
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

SIZES=(1024 16777216 1073741824)
[[ "$QUICK" == 1 ]] && SIZES=(16777216 1073741824)

cases=()
for size in "${SIZES[@]}"; do
  cases+=("32hosts-256gpu-allgather-${size}B")
done

variants=(full no-profile score-only no-curation no-reflection)
# LLM_CCL_VARIANTS=no-profile,score-only re-runs a subset (useful after a fix).
if [[ -n "${LLM_CCL_VARIANTS:-}" ]]; then
  IFS=',' read -r -a variants <<< "$LLM_CCL_VARIANTS"
fi
variant_flags() {
  case "$1" in
    full)          printf '' ;;
    no-profile)    printf '%s' '--disable-profile-data' ;;
    score-only)    printf '%s' '--ablation-score-only-feedback' ;;
    no-curation)   printf '%s' '--ablation-full-history' ;;
    no-reflection) printf '%s' '--disable-reflection' ;;
    *) die "unknown variant: $1" ;;
  esac
}

for variant in "${variants[@]}"; do
  flags=()
  raw="$(variant_flags "$variant")"
  [[ -n "$raw" ]] && read -r -a flags <<< "$raw"

  if [[ "$variant" == "no-profile" || "$variant" == "score-only" ]]; then
    require_flow_sim_profile
  fi
  log "Fig. 11(b): variant ${variant} (${flags[*]:-no extra flags})"
  ensure_bundle h800_multirail "abl-${variant}" "${cases[@]}"
  "$PIPELINE" search "$B" "${SEARCH_ARGS[@]}" "${flags[@]}"
  run_select
  run_resim
  assert_success "Fig. 11(b) variant ${variant}"
  run_report
  collect_results "fig11b_${variant}"
done

log "done: compare final syccl_algbw_gbps per size across $LLM_CCL_RESULTS/fig11b_*.csv"
log "expected at 1 GB: score-only lowest (~64% of full), others ~89-91%"
