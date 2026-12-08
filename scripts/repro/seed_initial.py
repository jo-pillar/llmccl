#!/usr/bin/env python3
"""Seed a bundle with the initial Program's evaluation — no LLM required.

The paper's numbers come from the *searched* schedule, which needs a model. This
script produces the other half: it runs the tracked initial program through the
same evaluator the search uses, writes a real evaluation artifact, and marks the
case as searched + pending so that `select`, `resim`, `nccl-baseline`, `report`
and `collect.py` all work.

Two uses:

* verify the deterministic half of the pipeline before spending model calls;
* give a bundle something to re-simulate when no endpoint is available at all.

It is not a substitute for the search: the initial program is one sample, and the
paper's quality claims are about what the search finds.

Usage:
    seed_initial.py runs/llm-ccl/h800_multirail/demo [--case ID ...] [--force]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EVALUATOR_DIR = REPO_ROOT / "agent" / "datasets" / "syccl" / "scheme1_direct_events"
DEFAULT_FLOW_SIM_BIN = (
    REPO_ROOT
    / "agent/datasets/syccl/scheme1_direct_events/flow-sim-rs/target/release/flow-sim-rs"
)


def evaluate_one(case_dir: Path, flow_sim_bin: Path) -> dict:
    """Child mode: import the evaluator with the right environment and run it."""
    sys.path.insert(0, str(EVALUATOR_DIR))
    os.environ["SYCCL_BASE_CONFIG"] = str(case_dir / "config.json")
    os.environ["SYCCL_EVAL_ARTIFACT_DIR"] = str(case_dir / "search" / "attempt-0001" / "eval_artifacts")
    os.environ["FLOW_SIM_BIN"] = str(flow_sim_bin)
    import evaluator  # noqa: E402  (import after the environment is set)

    return evaluator.evaluate(str(case_dir / "init_program.py"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bundle", nargs="?", type=Path)
    parser.add_argument("--case", action="append", dest="cases")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--flow-sim-bin", type=Path, default=DEFAULT_FLOW_SIM_BIN)
    parser.add_argument("--evaluate-one", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.evaluate_one:
        metrics = evaluate_one(args.evaluate_one.resolve(), args.flow_sim_bin)
        print(json.dumps(metrics))
        return

    if not args.bundle:
        parser.error("bundle is required")

    bundle = args.bundle.expanduser().resolve()
    flow_sim_bin = args.flow_sim_bin.expanduser().resolve()
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if not flow_sim_bin.is_file():
        sys.exit(f"error: flow-sim-rs not found at {flow_sim_bin}; set --flow-sim-bin")

    selected = set(args.cases or ())
    unknown = selected - set(manifest["cases"])
    if unknown:
        sys.exit(f"error: unknown case(s): {sorted(unknown)}")

    failures = []
    for case_id, case in sorted(manifest["cases"].items()):
        if selected and case_id not in selected:
            continue
        if case.get("selection", {}).get("status") == "succeeded" and not args.force:
            print(f"skip {case_id}: already selected")
            continue

        case_dir = bundle / "cases" / case_id
        attempt_dir = case_dir / "search" / "attempt-0001"
        (attempt_dir / "eval_artifacts").mkdir(parents=True, exist_ok=True)

        completed = subprocess.run(
            [sys.executable, __file__, "--evaluate-one", str(case_dir),
             "--flow-sim-bin", str(flow_sim_bin)],
            capture_output=True, text=True, timeout=1800,
        )
        if completed.returncode != 0:
            print(f"fail {case_id}: evaluator exited {completed.returncode}: "
                  f"{completed.stderr.strip()[-400:]}")
            failures.append(case_id)
            continue
        try:
            metrics = json.loads(completed.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            print(f"fail {case_id}: could not parse evaluator output")
            failures.append(case_id)
            continue

        if float(metrics.get("validity", 0)) < 1.0:
            print(f"fail {case_id}: initial program is not valid: {metrics}")
            failures.append(case_id)
            continue

        case["search"] = {
            "status": "succeeded",
            "attempts": [{"id": "attempt-0001", "status": "succeeded",
                          "path": str(attempt_dir.relative_to(bundle))}],
            "latest_successful_attempt": "attempt-0001",
        }
        case["selection"] = {"status": "pending"}
        case["resim"] = {"status": "pending"}
        case_dir.joinpath("search", "attempt-0001", "search.log").write_text(
            f"(00:00:00) seeded from init_program.py, no LLM\n"
            f"(00:00:00) New best score: {metrics.get('combined_score')} at chain 0\n",
            encoding="utf-8",
        )
        print(f"ok   {case_id}: score={metrics.get('combined_score'):.4f}")

    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    if failures:
        sys.exit(f"error: {len(failures)} case(s) failed: {failures}")
    print("\nnext: ./llm-ccl.sh select <bundle> && ./llm-ccl.sh resim <bundle>")


if __name__ == "__main__":
    main()
