#!/usr/bin/env bash
# Fig. 9(a): run-to-run stability at 256 KB, 16 MB and 1 GB on 256-GPU H800.
#
# Each repeat needs its own bundle: `search` resumes a bundle, so reusing a
# launch-id would silently skip the already-succeeded cases. See README 8.2.
#   ./scripts/repro/fig9a_stability.sh --quick          # 3 repeats (overrides LLM_CCL_REPEATS)
#   LLM_CCL_REPEATS=10 ./scripts/repro/fig9a_stability.sh

USAGE="usage: fig9a_stability.sh [--quick]   (LLM_CCL_REPEATS=N overrides the count)"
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

REPS="$LLM_CCL_REPEATS"
[[ "$QUICK" == 1 ]] && REPS=3

SIZES=(262144 16777216 1073741824)
cases=(
  32hosts-256gpu-allgather-262144B
  32hosts-256gpu-allgather-16777216B
  32hosts-256gpu-allgather-1073741824B
)

log "Fig. 9(a): ${REPS} repeats x 3 sizes on 32hosts-256gpu"
for ((i = 1; i <= REPS; i++)); do
  id="$(printf 'stability-%02d' "$i")"
  log "repeat ${i}/${REPS} -> ${id}"
  bundle_id="${id}${LLM_CCL_LAUNCH_SUFFIX:-}"
  if [[ -f "$LLM_CCL_RUN_ROOT/h800_multirail/$bundle_id/manifest.json" ]]; then
    die "repeat bundle $bundle_id already exists; a re-run would reuse the same
    candidates (CV would be a fake 0). Remove it or use a different --suffix."
  fi
  ensure_bundle h800_multirail "$id" "${cases[@]}"
  run_search
  run_select
  run_resim
  assert_success "Fig. 9(a) repeat ${id}"
  run_report
  collect_results "fig9a_$id"
done

log "aggregating the spread across repeats"
"$(python_bin)" "$SCRIPT_DIR/fig9a_cv.py" "$LLM_CCL_RESULTS" \
  --match="${LLM_CCL_LAUNCH_SUFFIX:-}" \
  --expect-repeats "$REPS" \
  --expect-sizes "$(IFS=,; echo "${SIZES[*]}")" \
  --output "$LLM_CCL_RESULTS/fig9a_cv${LLM_CCL_LAUNCH_SUFFIX:-}.csv" \
  --plot "$LLM_CCL_RESULTS/fig9a_cv${LLM_CCL_LAUNCH_SUFFIX:-}.png"

log "done: $LLM_CCL_RESULTS/fig9a_cv${LLM_CCL_LAUNCH_SUFFIX:-}.csv"
