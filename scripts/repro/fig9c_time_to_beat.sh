#!/usr/bin/env bash
# Fig. 10(c): FlowSim-rs estimate of time to reach a baseline on H800.
#
# Reuses the Fig. 9(c)(d) bundle: its search logs supply the candidate trace and its
# case configs feed the SyCCL baseline solve. See README 8.3.
#   ./scripts/repro/fig9c_time_to_beat.sh

USAGE="usage: fig9c_time_to_beat.sh [--quick] [--suffix S]"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"
parse_flags "$@"

require_agent
require_flow_sim
require_syccl

B="${FIG9_H800_BUNDLE:-$LLM_CCL_RUN_ROOT/h800_multirail/fig9-h800${LLM_CCL_LAUNCH_SUFFIX:-}}"
[[ -f "$B/manifest.json" ]] || die \
  "no bundle at $B; run ./scripts/repro/fig9_h800.sh first (with the same --suffix) or set FIG9_H800_BUNDLE"

if [[ "$LLM_CCL_SKIP_SYCCL_SOLVE" == 1 ]]; then
  die "time-to-beat needs the SyCCL baseline; unset LLM_CCL_SKIP_SYCCL_SOLVE"
fi

# --quick keeps the MILP from dominating the wall clock.
if [[ "$QUICK" == 1 ]]; then
  LLM_CCL_SYCCL_TIMEOUT=1800
  flow_timeout=600
else
  LLM_CCL_SYCCL_TIMEOUT="${LLM_CCL_SYCCL_TIMEOUT:-36000}"
  flow_timeout="$LLM_CCL_FLOW_SIM_TIMEOUT"
fi
export LLM_CCL_SYCCL_TIMEOUT

if [[ -f "$B/multirail-10h.json" && -z "${LLM_CCL_SOLVE_TEMPLATE:-}" ]]; then
  LLM_CCL_SOLVE_TEMPLATE="$B/multirail-10h.json"
fi
run_syccl_solve

log "time-to-beat (re-scores logged candidates and baselines under one SyCCL config)"
"$PIPELINE" time-to-beat "$B" \
  --flow-sim-bin "$LLM_CCL_FLOW_SIM_BIN" \
  --flow-sim-timeout "$flow_timeout" \
  --algorithm ring --algorithm tree

[[ -s "$B/reports/time_to_beat.json" ]] || die \
  "Fig. 10(c): no time_to_beat.json under $B/reports; see the time-to-beat output above"
beats="$("$(python_bin)" - "$B/reports/time_to_beat.json" <<'PY'
import json, sys
try:
    data = json.load(open(sys.argv[1], encoding="utf-8"))
except (OSError, ValueError) as exc:
    print(f"unreadable: {exc}", file=sys.stderr)
    raise SystemExit(1)
summary = data.get("summary")
print(int(summary.get("beat_best_available", 0)) if isinstance(summary, dict) else -1)
PY
)" || die "Fig. 10(c): could not read $B/reports/time_to_beat.json"
if [[ "${beats:-0}" -eq -1 ]]; then
  die "Fig. 10(c): unexpected time_to_beat.json schema (no summary object)"
fi
if [[ "${beats:-0}" -eq 0 && "${LLM_CCL_ALLOW_NO_BEAT:-0}" != "1" ]]; then
  die "Fig. 10(c): no case beat any baseline (see $B/reports/time_to_beat.csv).
    Check that syccl-solve produced a baseline, or set LLM_CCL_ALLOW_NO_BEAT=1."
fi

log "done: $B/reports/time_to_beat.csv"
