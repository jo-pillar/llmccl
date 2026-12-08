#!/usr/bin/env bash
# Fig. 10: backbone sensitivity on 256-GPU H800 AllGather.
#
# Set the backbones to compare as a comma-separated LiteLLM route list, e.g.
#   LLM_CCL_BACKBONES='openai/gpt-5.6-sol,openai/qwen3.5-27b,openai/deepseek-v4-flash' \
#     ./scripts/repro/fig10_backbone.sh
# Each entry is served by LLM_CCL_API_BASE. See README 8.4.
#   ./scripts/repro/fig10_backbone.sh --quick   # 3 sizes instead of 11

USAGE="usage: fig10_backbone.sh [--quick]   (LLM_CCL_BACKBONES=a,b,c)"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"
parse_flags "$@"

require_agent
require_model
require_uv
require_flow_sim
require_syccl

SIZES=(1024 4096 16384 65536 262144 1048576 4194304 16777216 67108864 268435456 1073741824)
[[ "$QUICK" == 1 ]] && SIZES=(4096 1048576 67108864)

IFS=',' read -r -a BACKBONES <<< "${LLM_CCL_BACKBONES:-$LLM_CCL_MODEL}"
for i in "${!BACKBONES[@]}"; do
  BACKBONES[$i]="${BACKBONES[$i]//[[:space:]]/}"
done
cleaned=()
for m in "${BACKBONES[@]}"; do [[ -n "$m" ]] && cleaned+=("$m"); done
BACKBONES=("${cleaned[@]}")
if [[ ${#BACKBONES[@]} -lt 2 ]]; then
  die "Fig. 10 compares backbones; set LLM_CCL_BACKBONES=a,b,c (got ${#BACKBONES[@]})"
fi

cases=()
for size in "${SIZES[@]}"; do
  cases+=("32hosts-256gpu-allgather-${size}B")
done

index=0
for model in "${BACKBONES[@]}"; do
  index=$((index + 1))
  id="backbone-$(printf '%02d' "$index")-$(printf '%s' "${model##*/}" | tr -c '[:alnum:].-' '_')"
  log "Fig. 10: ${model} -> ${id}"
  LLM_CCL_MODEL="$model"
  build_search_args
  ensure_bundle h800_multirail "$id" "${cases[@]}"
  run_search
  run_select
  run_resim
  assert_success "Fig. 10 ${model}"
  run_report
  collect_results "fig10_$id"
done

log "done: compare syccl_algbw_gbps across $LLM_CCL_RESULTS/fig10_backbone-*.csv"
log "also check that every case reports resim_status=succeeded (legality, all backbones)"
