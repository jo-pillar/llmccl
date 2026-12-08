#!/usr/bin/env bash
# Fig. 13(a) diagnostic: best-so-far evaluator score updates.
#
# Pure post-processing: reads the search logs of the Fig. 9(c)(d) bundle, so no model
# calls and no simulator run. See README 8.5.
#   ./scripts/repro/fig11a_iterative.sh

USAGE="usage: fig11a_iterative.sh [--suffix S]"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"
parse_flags "$@"

require_agent

B="${FIG9_H800_BUNDLE:-$LLM_CCL_RUN_ROOT/h800_multirail/fig9-h800${LLM_CCL_LAUNCH_SUFFIX:-}}"
[[ -f "$B/manifest.json" ]] || die \
  "no bundle at $B; run ./scripts/repro/fig9_h800.sh first or set FIG9_H800_BUNDLE"

if [[ -n "${FIG9_H800_BUNDLE:-}" && -n "${LLM_CCL_LAUNCH_SUFFIX:-}" ]]; then
  warn "--suffix renames the outputs when a bundle is set explicitly"
fi
mkdir -p "$LLM_CCL_RESULTS"
log "Fig. 13(a): aggregating best-score updates from $B"
"$(python_bin)" "$SCRIPT_DIR/fig11a_curve.py" "$B" \
  --output "$LLM_CCL_RESULTS/fig11a${LLM_CCL_LAUNCH_SUFFIX:-}.csv" \
  --plot "$LLM_CCL_RESULTS/fig11a${LLM_CCL_LAUNCH_SUFFIX:-}.png"

curve="$LLM_CCL_RESULTS/fig11a${LLM_CCL_LAUNCH_SUFFIX:-}.csv"
[[ -f "$curve" ]] || die "the curve tool produced no CSV at $curve"
rows=$(( $(wc -l < "$curve") - 1 ))
if [[ "$rows" -le 1 && "${LLM_CCL_ALLOW_FLAT:-0}" != "1" ]]; then
  die "Fig. 11(a): only $rows iteration(s) — no candidate beat the initial program.
    This cannot reproduce the 40-iteration curve. Re-run the search with a larger
    --max-generations, or set LLM_CCL_ALLOW_FLAT=1 to accept a flat curve."
fi

log "done: $LLM_CCL_RESULTS/fig11a${LLM_CCL_LAUNCH_SUFFIX:-}.csv and .png"
