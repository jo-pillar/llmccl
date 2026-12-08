#!/usr/bin/env bash
# Shared configuration and helpers for the LLM-CCL reproduction scripts.
#
# Every script in this directory sources this file, so configuration lives in one
# place. Override anything through the environment, or put it in the optional,
# git-ignored scripts/repro/repro.env:
#
#   LLM_CCL_MODEL           LiteLLM route, e.g. openai/my-model
#   LLM_CCL_API_BASE        OpenAI-compatible endpoint
#   LLM_CCL_API_KEY         API key (never commit it)
#   LLM_CCL_JOBS            concurrent cases searched at once (default 8)
#   LLM_CCL_SYCCL_JOBS      concurrent SyCCL baseline solves (default 1)
#   LLM_CCL_SEARCH_TIMEOUT  per-case search budget in seconds (default 7200)
#   LLM_CCL_RUN_ROOT        where bundles are written (default runs/llm-ccl)
#   LLM_CCL_RESULTS         where CSV/PNG results are written (default results)
#
# Usage: source scripts/repro/common.sh; then call the helpers below.

set -euo pipefail

if (( BASH_VERSINFO[0] < 4 || (BASH_VERSINFO[0] == 4 && BASH_VERSINFO[1] < 4) )); then
  printf '[error] bash >= 4.4 required (found %s)\n' "$BASH_VERSION" >&2
  exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
: "${PIPELINE:=$REPO_ROOT/llm-ccl.sh}"

log()  { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m[warn] %s\033[0m\n' "$*" >&2; }
die()  { printf '\033[1;31m[error] %s\033[0m\n' "$*" >&2; exit 1; }

# Fill only variables the caller has not already set, so that
#   LLM_CCL_JOBS=2 ./fig9_h800.sh
# wins over the file.
load_env_file() {
  local file="$1" line key value
  [[ -f "$file" ]] || return 0
  while IFS= read -r line || [[ -n "$line" ]]; do
    [[ "$line" =~ ^[[:space:]]*# ]] && continue
    [[ "$line" =~ ^[[:space:]]*$ ]] && continue
    [[ "$line" != *=* ]] && continue
    key="${line%%=*}"
    value="${line#*=}"
    key="${key//[[:space:]]/}"
    key="${key#export}"
    [[ -z "$key" ]] && continue
    [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || { warn "ignoring malformed key in $file: $key"; continue; }
    [[ -v "$key" ]] && continue
    # strip an inline comment that follows whitespace, then surrounding space/quotes
    value="${value%%[[:space:]]#*}"
    value="${value#"${value%%[![:space:]]*}"}"
    value="${value%"${value##*[![:space:]]}"}"
    if [[ ${#value} -ge 2 && ( "$value" == \"*\" || "$value" == \'*\' ) ]]; then
      value="${value:1:${#value}-2}"
    fi
    export "$key=$value"
  done < "$file"
}

load_env_file "$REPO_ROOT/scripts/repro/repro.env"

: "${LLM_CCL_MODEL:=openai/deepseek-v4-flash}"
: "${LLM_CCL_API_BASE:=http://127.0.0.1:8000/v1}"
: "${LLM_CCL_API_KEY:=}"
: "${LLM_CCL_JOBS:=8}"
: "${LLM_CCL_SEARCH_TIMEOUT:=7200}"
: "${LLM_CCL_MAX_GENERATIONS:=160}"
: "${LLM_CCL_K_CANDIDATES:=4}"
: "${LLM_CCL_REPEATS:=10}"
: "${LLM_CCL_SKIP_SYCCL_SOLVE:=0}"
: "${LLM_CCL_SYNTHESIZE_BIN:=$REPO_ROOT/syccl/build/synthesize}"
: "${LLM_CCL_FLOW_SIM_BIN:=$REPO_ROOT/agent/datasets/syccl/scheme1_direct_events/flow-sim-rs/target/release/flow-sim-rs}"
: "${LLM_CCL_RUN_ROOT:=$REPO_ROOT/runs/llm-ccl}"
: "${LLM_CCL_RESIM_TIMEOUT:=1800}"
: "${LLM_CCL_BASELINE_TIMEOUT:=1800}"
: "${LLM_CCL_FLOW_SIM_TIMEOUT:=1800}"
: "${LLM_CCL_RESULTS:=$REPO_ROOT/results}"
: "${QUICK:=0}"

export LLM_CCL_MODEL LLM_CCL_API_BASE LLM_CCL_API_KEY

parse_flags() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --quick) QUICK=1; shift ;;
      --suffix) LLM_CCL_LAUNCH_SUFFIX="${2:?--suffix needs a value}"; shift 2 ;;
      --suffix=*) LLM_CCL_LAUNCH_SUFFIX="${1#*=}"; shift ;;
      -h|--help)
        [[ -n "${USAGE:-}" ]] && printf '%s\n' "$USAGE"
        exit 0 ;;
      *) die "unknown argument: $1 (try --help)" ;;
    esac
  done
  export QUICK LLM_CCL_LAUNCH_SUFFIX
}

python_bin() { printf '%s' "$REPO_ROOT/agent/.venv/bin/python"; }

require_agent() {
  [[ -x "$REPO_ROOT/agent/.venv/bin/python" ]] \
    || die "agent environment missing; run ./scripts/setup.sh from the repository root"
}

require_uv() {
  [[ -x "$REPO_ROOT/.artifact-tools/bin/uv" ]] || command -v uv >/dev/null 2>&1 || die \
    "uv is missing; run ./scripts/setup.sh from the repository root or add uv to PATH"
}

require_flow_sim() {
  [[ -x "$LLM_CCL_FLOW_SIM_BIN" ]] || die \
    "FlowSim-rs not built at $LLM_CCL_FLOW_SIM_BIN
    Run ./scripts/setup.sh from the repository root or set LLM_CCL_FLOW_SIM_BIN."
}

require_syccl() {
  [[ -x "$LLM_CCL_SYNTHESIZE_BIN" ]] || die \
    "SyCCL not built at $LLM_CCL_SYNTHESIZE_BIN
    cmake -S syccl -B syccl/build -DSCIP_SUITE_DIR=... -DSCIP_PP_DIR=...
    (or set LLM_CCL_SYNTHESIZE_BIN)"
}

require_flow_sim_profile() {
  local help
  [[ -x "$LLM_CCL_FLOW_SIM_BIN" ]] || die "flow-sim-rs not found at $LLM_CCL_FLOW_SIM_BIN"
  help="$("$LLM_CCL_FLOW_SIM_BIN" batch-sketch --help 2>&1 || true)"
  grep -q -- "--no-profile" <<<"$help" || die \
    "$LLM_CCL_FLOW_SIM_BIN does not support --no-profile, which the profile-free
    ablation needs. Run ./scripts/setup.sh from the repository root to build FlowSim-rs."
}

require_model() {
  [[ -n "$LLM_CCL_MODEL" && -n "$LLM_CCL_API_BASE" ]] || die \
    "set LLM_CCL_MODEL and LLM_CCL_API_BASE (see scripts/repro/repro.env.example)"
  if [[ -z "$LLM_CCL_API_KEY" ]]; then
    warn "LLM_CCL_API_KEY is empty; use 'unused' for an unauthenticated endpoint if the client requires a key"
  fi
}

# Populates the global SEARCH_ARGS array. Call after require_model.
build_search_args() {
  SEARCH_ARGS=(
    --model "$LLM_CCL_MODEL"
    --api-base "$LLM_CCL_API_BASE"
    --max-generations "$LLM_CCL_MAX_GENERATIONS"
    --k-candidates "$LLM_CCL_K_CANDIDATES"
    --search-timeout "$LLM_CCL_SEARCH_TIMEOUT"
    --jobs "$LLM_CCL_JOBS"
    --flow-sim-bin "$LLM_CCL_FLOW_SIM_BIN"
  )
  [[ -n "$LLM_CCL_API_KEY" ]] && SEARCH_ARGS+=(--api-key "$LLM_CCL_API_KEY")
  return 0
}

# ensure_bundle <project> <launch-id> [case ...]
# Reuses an existing bundle instead of re-preparing it, so scripts are resumable.
ensure_bundle() {
  local project="$1" launch="$2"
  shift 2
  launch="${launch}${LLM_CCL_LAUNCH_SUFFIX:-}"
  B="$LLM_CCL_RUN_ROOT/$project/$launch"
  if [[ -f "$B/manifest.json" ]]; then
    if [[ $# -gt 0 ]]; then
      local missing
      missing="$("$(python_bin)" - "$B/manifest.json" "$@" <<'PY'
import json, sys
manifest = json.load(open(sys.argv[1], encoding="utf-8"))
have = set(manifest.get("cases", {}))
want = set(sys.argv[2:])
print(",".join(sorted(want - have)))
PY
)"
      local extra
      extra="$("$(python_bin)" - "$B/manifest.json" "$@" <<'PY'
import json, sys
manifest = json.load(open(sys.argv[1], encoding="utf-8"))
have = set(manifest.get("cases", {}))
want = set(sys.argv[2:])
print(",".join(sorted(have - want)))
PY
)"
      if [[ -n "$missing" || -n "$extra" ]]; then
        die "bundle $B does not match this run
    missing: ${missing:-(none)}
    extra:   ${extra:-(none)}
    (a --quick bundle and a full run cannot share a launch id; use --suffix or a new --launch-id)"
      fi
    fi
    log "reusing bundle $B"
    return 0
  fi
  local -a cases=()
  local c
  for c in "$@"; do cases+=(--case "$c"); done
  log "preparing $project -> $launch ($# cases)"
  "$PIPELINE" prepare "$project" --bundle-root "$LLM_CCL_RUN_ROOT" \
    --launch-id "$launch" "${cases[@]}"
}

run_search()   { log "search";   "$PIPELINE" search "$B" "${SEARCH_ARGS[@]}"; }
run_select()   { log "select";   "$PIPELINE" select "$B"; }
run_resim()    {
  log "resim (SyCCL re-simulation; this produces the paper numbers)"
  "$PIPELINE" resim "$B" \
    --synthesize-bin "$LLM_CCL_SYNTHESIZE_BIN" \
    --flow-sim-bin "$LLM_CCL_FLOW_SIM_BIN" \
    --resim-timeout "$LLM_CCL_RESIM_TIMEOUT"
}
run_report()   { log "report";   "$PIPELINE" report "$B"; }

run_nccl_baseline() {
  log "nccl-baseline (AllGather only, FlowSim-rs)"
  "$PIPELINE" nccl-baseline "$B" \
    --flow-sim-bin "$LLM_CCL_FLOW_SIM_BIN" --jobs "$LLM_CCL_JOBS" \
    --baseline-timeout "$LLM_CCL_BASELINE_TIMEOUT"
}

# The shipped templates cap the MILP at 5 h; the paper used 10 h. Build a patched
# copy once per topology family and reuse it for every solve path.
solve_template() {
  local project family template
  if [[ -n "${LLM_CCL_SOLVE_TEMPLATE:-}" ]]; then
    printf '%s' "$LLM_CCL_SOLVE_TEMPLATE"
    return 0
  fi
  project="$("$(python_bin)" - "${B:?run ensure_bundle first}/manifest.json" <<'PY'
import json, sys
print(json.load(open(sys.argv[1], encoding="utf-8")).get("project", ""))
PY
)"
  case "$project" in
    *clos*) family=clos ;;
    *)      family=multirail ;;
  esac
  template="$LLM_CCL_RESULTS/${family}-10h.json"
  if [[ ! -f "$template" ]]; then
    mkdir -p "$LLM_CCL_RESULTS"
    "$(python_bin)" - "$template" "$REPO_ROOT/agent/syccl_agents/config_templates/${family}.json" <<'PY'
import json, sys
dst, src = sys.argv[1], sys.argv[2]
data = json.load(open(src, encoding="utf-8"))
data["solver"]["mip_config"]["time_limit_h"] = 10
json.dump(data, open(dst, "w"), indent=2)
PY
    log "wrote $template (time_limit_h=10, matching the paper)" >&2
  fi
  printf '%s' "$template"
}

# run_syccl_solve [extra args...]
run_syccl_solve() {
  if [[ "$LLM_CCL_SKIP_SYCCL_SOLVE" == "1" ]]; then
    warn "skipping syccl-solve (LLM_CCL_SKIP_SYCCL_SOLVE=1)"
    return 0
  fi
  log "syccl-solve (MILP baseline; this is the slow stage)"
  local template
  template="$(solve_template)" || die "could not build the solve template"
  [[ -s "$template" ]] || die "solve template missing or empty: $template"
  "$PIPELINE" syccl-solve "$B" \
    --synthesize-bin "$LLM_CCL_SYNTHESIZE_BIN" \
    --syccl-config-template "$template" \
    --jobs "${LLM_CCL_SYCCL_JOBS:-1}" --syccl-threads "${LLM_CCL_SYCCL_THREADS:-8}" \
    --syccl-timeout "${LLM_CCL_SYCCL_TIMEOUT:-36000}" "$@"
}

# assert_success <stage>: fail when a run produced no usable case.
assert_success() {
  local stage="$1" ok total
  [[ -f "$B/manifest.json" ]] || die "$stage: no manifest at $B/manifest.json"
  read -r ok total < <("$(python_bin)" - "$B/manifest.json" <<'PY'
import json, sys
try:
    cases = json.load(open(sys.argv[1], encoding="utf-8")).get("cases", {})
except (OSError, ValueError, AttributeError) as exc:
    print(f"unreadable manifest: {exc}", file=sys.stderr)
    raise SystemExit(1)
ok = sum(1 for c in cases.values() if (c.get("resim") or {}).get("status") == "succeeded")
print(ok, len(cases))
PY
) || die "$stage: cannot summarize $B/manifest.json"
  if [[ "${ok:-0}" -eq 0 ]]; then
    die "$stage produced no usable case (0/${total:-?} re-simulated); see $B/manifest.json and the per-case resim/ logs"
  fi
}

collect_results() {  # collect_results <name>
  local name="$1${LLM_CCL_LAUNCH_SUFFIX:-}"
  mkdir -p "$LLM_CCL_RESULTS"
  log "collecting AlgBW -> $LLM_CCL_RESULTS/$name.csv"
  "$(python_bin)" "$REPO_ROOT/scripts/repro/collect.py" "$B" \
    --output "$LLM_CCL_RESULTS/$name.csv"
}
