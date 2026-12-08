#!/usr/bin/env python3
"""Aggregate per-case algorithm bandwidth (AlgBW) from an LLM-CCL bundle.

AlgBW follows the paper: total collective payload divided by the completion time
produced by SyCCL's re-simulation, in decimal GB/s:

    AlgBW [GB/s] = total_message_size [B] / time_us [us] / 1000

Two numbers are kept side by side because they answer different questions:

  * ``syccl_time_us`` -- the paper's metric. Deterministic given a candidate.
  * ``flow_time_us``  -- the search's ranking metric (FlowSim-rs). This is also
    what the NCCL-like baselines are measured with, so a flow-vs-flow ratio is
    apples to apples, while the SyCCL number is the one to compare with the
    paper's absolute values.

Usage:
    collect.py runs/llm-ccl/v100_dgx2_clos_scale/fig9b --output results/fig9b_scale.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


def load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def algbw(total_bytes: int, time_us: float | None) -> str:
    if not time_us or time_us <= 0:
        return ""
    return f"{total_bytes / time_us / 1000:.4f}"


def fmt(value) -> str:
    return "" if value in (None, "") else str(value)


def baseline_times(bundle: Path) -> dict[tuple[str, str], float]:
    payload = load_json(bundle / "reports" / "nccl_baseline_report.json")
    if not isinstance(payload, dict):
        return {}
    out: dict[tuple[str, str], float] = {}
    for row in payload.get("cases", []):
        if row.get("baseline_status") != "succeeded":
            continue
        try:
            out[(row["case_id"], row["baseline"])] = float(row["baseline_time_us"])
        except (KeyError, TypeError, ValueError):
            continue
    return out


def resim_time(bundle: Path, case: dict) -> float | None:
    resim = case.get("resim") or {}
    if resim.get("status") != "succeeded":
        return None
    raw = resim.get("output")
    if not isinstance(raw, str) or not raw:
        return None
    payload = load_json(bundle / raw)
    if not isinstance(payload, dict):
        return None
    try:
        return float(payload["Time"])
    except (KeyError, TypeError, ValueError):
        return None


def build_rows(bundle: Path) -> list[dict]:
    manifest = load_json(bundle / "manifest.json")
    if not isinstance(manifest, dict):
        sys.exit(f"error: no readable manifest.json under {bundle}")
    baselines = baseline_times(bundle)

    rows = []
    for case_id, case in sorted(manifest.get("cases", {}).items()):
        total = int(case.get("total_message_size") or 0)
        gpus = int(case.get("gpu_count") or 1)
        row = {
            "case_id": case_id,
            "scale": fmt(case.get("scale")),
            "gpu_count": gpus,
            "collective": fmt(case.get("collective")),
            "total_message_size": total,
            "search_status": fmt((case.get("search") or {}).get("status")),
            "selection_status": fmt((case.get("selection") or {}).get("status")),
            "resim_status": fmt((case.get("resim") or {}).get("status")),
        }

        flow_us = (case.get("selection") or {}).get("time_us")
        try:
            flow_us = float(flow_us) if flow_us not in (None, "") else None
        except (TypeError, ValueError):
            flow_us = None
        row["flow_time_us"] = "" if flow_us is None else f"{flow_us:.3f}"
        row["flow_algbw_gbps"] = algbw(total, flow_us)

        syccl_us = resim_time(bundle, case)
        row["syccl_time_us"] = "" if syccl_us is None else f"{syccl_us:.3f}"
        row["syccl_algbw_gbps"] = algbw(total, syccl_us)

        solve_us = (case.get("syccl_solve") or {}).get("time_us")
        try:
            solve_us = float(solve_us) if solve_us not in (None, "") else None
        except (TypeError, ValueError):
            solve_us = None
        row["syccl_solve_time_us"] = "" if solve_us is None else f"{solve_us:.3f}"
        row["syccl_solve_algbw_gbps"] = algbw(total, solve_us)

        for algorithm in ("ring", "tree"):
            base_us = baselines.get((case_id, algorithm))
            row[f"{algorithm}_time_us"] = "" if base_us is None else f"{base_us:.3f}"
            row[f"{algorithm}_algbw_gbps"] = algbw(total, base_us)

        if syccl_us and row["ring_time_us"]:
            row["speedup_over_ring"] = f"{float(row['ring_time_us']) / syccl_us:.3f}"
        else:
            row["speedup_over_ring"] = ""

        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bundle", type=Path, help="bundle directory (contains manifest.json)")
    parser.add_argument("--output", type=Path, help="write CSV here (default: stdout only)")
    parser.add_argument("--strict", action="store_true",
                        help="exit 2 when any case failed to produce a number")
    args = parser.parse_args()

    bundle = args.bundle.expanduser().resolve()
    rows = build_rows(bundle)
    if not rows:
        sys.exit(f"error: bundle {bundle} contains no cases")

    fieldnames = list(rows[0].keys())
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {args.output} ({len(rows)} cases)")

    widths = {key: max(len(key), *(len(str(row[key])) for row in rows)) for key in fieldnames}
    print("  ".join(key.ljust(widths[key]) for key in fieldnames))
    for row in rows:
        print("  ".join(str(row[key]).ljust(widths[key]) for key in fieldnames))

    ok = sum(1 for row in rows if row["syccl_time_us"])
    print(f"\n{ok}/{len(rows)} cases re-simulated successfully", file=sys.stderr)
    if ok < len(rows):
        print("cases without a SyCCL number have an empty syccl_algbw_gbps column; "
              "check resim_status and the per-case resim/ logs", file=sys.stderr)
        if ok == 0 or args.strict:
            print(f"error: only {ok}/{len(rows)} cases produced a number", file=sys.stderr)
            sys.exit(2)


if __name__ == "__main__":
    main()
