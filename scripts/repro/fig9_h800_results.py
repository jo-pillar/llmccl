#!/usr/bin/env python3
"""Evaluate Fig. 9(c)(d) baselines with the selected LLM-CCL candidate's config."""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

from collect import resim_time


def positive_time(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"invalid completion time {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"invalid completion time {value!r}")
    return value


def run_logged(command: list[str], output: Path, timeout: float, *, cwd: Path | None = None) -> None:
    output.unlink(missing_ok=True)
    log_path = output.with_suffix(".log")
    with log_path.open("w", encoding="utf-8") as log:
        try:
            subprocess.run(
                command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT,
                timeout=timeout, check=True,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise ValueError(f"{exc} (see {log_path})") from exc


def run_syccl(binary: Path, config: Path, command: list[str], output: Path, timeout: float) -> dict:
    run_logged([str(binary), "-f", str(config), *command, "-o", str(output)],
               output, timeout, cwd=binary.parent.parent)
    return json.loads(output.read_text(encoding="utf-8"))


def nccl_time(case: dict, config: Path, out: Path, binary: Path, flow_sim: Path,
              timeout: float) -> tuple[float, str]:
    output = out / "nccl.json"
    if case["collective"] == "allgather":
        report = run_syccl(binary, config, ["ncclsim", "--summary-only"], output, timeout)
        if report["coll_name"] != "allgather" or report["ngpus"] != case["gpu_count"]:
            raise ValueError("NCCL summary topology or collective differs from the case")
        variants = zip(report["alg_times"], report["alg_names"], strict=True)
        return min((positive_time(time), name) for time, name in variants)
    if case["collective"] != "alltoall":
        raise ValueError(f"unsupported collective {case['collective']!r}")

    # Root 0 sends to the other GPUs on its host, which relay their own rail's
    # remote traffic. The existing expander assigns each (src, dst) chunk its
    # route and the AllToAll epoch order, then SyCCL evaluates the schedule.
    hosts = json.loads(config.read_text(encoding="utf-8"))["hosts"]
    host_count, gpus_per_host = hosts["host_num"], hosts["host_gpu_num"]
    plan = [[0, 1, 0, 0, list(range(1, gpus_per_host))]]
    for rail in range(gpus_per_host):
        destinations = [host * gpus_per_host + rail for host in range(1, host_count)]
        plan.append([1, 3, rail, rail, destinations])
    sketch = out / "nccl-sketch.json"
    sketch.write_text(json.dumps(plan) + "\n", encoding="utf-8")
    translated = out / "nccl-translated.json"
    run_logged([str(flow_sim), "translate-sketch", "--config", str(config),
                "--sketch", str(sketch), "--output", str(translated)], translated, timeout)
    report = run_syccl(binary, config, ["resim", "-i", str(translated)], output, timeout)
    return positive_time(report["Time"]), "allpairs_alltoall"


def collect_case(bundle: Path, case_id: str, case: dict, binary: Path, flow_sim: Path,
                 timeout: float) -> dict:
    search = case["search"]
    selection = case["selection"]
    attempt = next((a for a in search["attempts"] if a["id"] == selection.get("attempt_id")), None)
    if attempt is None and search["attempts"]:
        attempt = search["attempts"][-1]
    exit_code = attempt.get("exit_code") if attempt else None
    solve = case["syccl_solve"]
    row = {
        "case_id": case_id,
        "collective": case["collective"],
        "gpu_count": case["gpu_count"],
        "total_message_bytes": case["total_message_size"],
        "search_status": "timed_out" if exit_code == 124 else search["status"],
        "search_exit_code": exit_code,
        "selection_status": selection["status"],
        "llm_ccl_status": case["resim"]["status"],
        "llm_ccl_time_us": None,
        "llm_ccl_algbw_gib_s": None,
        "nccl_status": "skipped",
        "nccl_variant": None,
        "nccl_time_us": None,
        "nccl_algbw_gib_s": None,
        "syccl_status": "timed_out" if solve.get("exit_code") == 124 else solve["status"],
        "syccl_time_us": None,
        "syccl_algbw_gib_s": None,
    }
    try:
        row["llm_ccl_time_us"] = positive_time(resim_time(bundle, case))
    except ValueError as exc:
        print(f"{case_id}: LLM-CCL re-simulation has no usable result ({exc})", file=sys.stderr)
        return row

    case_dir = bundle / "cases" / case_id
    config = case_dir / "best" / "candidate-config.json"
    out = case_dir / "resim"
    try:
        row["nccl_time_us"], row["nccl_variant"] = nccl_time(case, config, out, binary, flow_sim, timeout)
        row["nccl_status"] = "succeeded"
    except (OSError, ValueError, KeyError, TypeError) as exc:
        row["nccl_status"] = "failed"
        print(f"{case_id}: NCCL baseline failed: {exc}", file=sys.stderr)

    if solve["status"] == "succeeded":
        try:
            syccl = run_syccl(binary, config, ["resim", "-i", str(bundle / solve["output"])],
                              out / "syccl-baseline.json", timeout)
            row["syccl_time_us"] = positive_time(syccl["Time"])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            row["syccl_status"] = "resim_failed"
            print(f"{case_id}: SyCCL baseline re-simulation failed: {exc}", file=sys.stderr)
    elif row["syccl_status"] != "timed_out":
        print(f"{case_id}: SyCCL solve {solve['status']}: {solve.get('reason', '')}", file=sys.stderr)

    for method in ("llm_ccl", "nccl", "syccl"):
        time = row[f"{method}_time_us"]
        if time is not None:
            row[f"{method}_algbw_gib_s"] = case["total_message_size"] * 1e6 / (time * 2**30)
    return row


def plot(rows: list[dict], destination: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4), layout="constrained")
    for ax, collective, title in zip(
        axes, ("allgather", "alltoall"), ("(c) H800 AllGather", "(d) H800 AllToAll"), strict=True
    ):
        panel = [row for row in rows if row["collective"] == collective]
        sizes = [row["total_message_bytes"] for row in panel]
        for method, label, marker in (("llm_ccl", "LLM-CCL", "o"), ("syccl", "SyCCL", "s"),
                                       ("nccl", "NCCL baseline", "^")):
            values = [row[f"{method}_algbw_gib_s"] for row in panel]
            if any(value is not None for value in values):
                ax.plot(sizes, values, marker=marker, label=label)
        ax.set(xscale="log", yscale="log", xlabel="Total message size (B)",
               ylabel="Algorithm bandwidth (GiB/s)", title=title)
        ax.set_xscale("log", base=2)
        if ax.lines:
            ax.legend()
        ax.grid(alpha=0.3)
    fig.savefig(destination, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--synthesize-bin", required=True, type=Path)
    parser.add_argument("--flow-sim-bin", required=True, type=Path)
    parser.add_argument("--timeout", default=1800, type=float, help="seconds per baseline simulation")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--plot", required=True, type=Path)
    args = parser.parse_args()

    bundle = args.bundle.resolve()
    binary = args.synthesize_bin.expanduser().resolve()
    flow_sim = args.flow_sim_bin.expanduser().resolve()
    cases = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))["cases"]
    if not cases or args.timeout <= 0 or not math.isfinite(args.timeout):
        parser.error("provide a nonempty bundle and a positive simulation timeout")
    ordered = sorted(cases.items(), key=lambda item: (item[1]["collective"], item[1]["total_message_size"]))
    rows = [collect_case(bundle, case_id, case, binary, flow_sim, args.timeout) for case_id, case in ordered]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    incomplete = [row["case_id"] for row in rows
                  if row["search_status"] not in {"succeeded", "timed_out"}
                  or row["llm_ccl_time_us"] is None or row["nccl_time_us"] is None
                  or row["syccl_status"] not in {"succeeded", "timed_out"}]
    if any(row["llm_ccl_time_us"] is not None for row in rows):
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        plot(rows, args.plot)
        print(f"wrote {args.plot}")
    syccl_count = sum(row["syccl_time_us"] is not None for row in rows)
    print(f"wrote {args.output} ({len(rows)} cases; {syccl_count} SyCCL baseline times)")
    if incomplete:
        sys.exit(f"incomplete Fig. 9 workflow for {', '.join(incomplete)}; see {args.output}")


if __name__ == "__main__":
    main()
