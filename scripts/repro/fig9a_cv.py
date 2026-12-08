#!/usr/bin/env python3
"""Aggregate Fig. 9(a): spread of AlgBW across independent repeats.

Reads the per-repeat CSVs written by fig9a_stability.sh (fig9a_stability-*.csv)
and reports, per message size, the mean and coefficient of variation of the SyCCL
re-simulation bandwidth. One repeat cannot show spread; the script says so.

Usage:
    fig9a_cv.py results --output results/fig9a_cv.csv --plot results/fig9a_cv.png
"""

from __future__ import annotations

import argparse
import csv
import glob
import re
import statistics
import sys
from pathlib import Path


def load(results: Path, match: str = "") -> list[dict]:
    rows = []
    for path in sorted(glob.glob(str(results / "fig9a_stability-*.csv"))):
        stem = Path(path).stem
        if match:
            if not stem.endswith(match):
                continue
        elif not re.fullmatch(r"fig9a_stability-\d\d", stem):
            continue
        with open(path, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("resim_status") != "succeeded":
                    continue
                try:
                    value = float(row["syccl_algbw_gbps"])
                except (KeyError, TypeError, ValueError):
                    continue
                if value > 0:
                    rows.append({"size": int(row["total_message_size"]), "algbw": value,
                                 "repeat": Path(path).stem})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", type=Path, help="directory holding fig9a_stability-*.csv")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--plot", type=Path)
    parser.add_argument("--match", default="", help="only read CSVs whose name ends with this")
    parser.add_argument("--expect-repeats", type=int, default=0,
                        help="fail when a size does not have exactly this many repeats")
    parser.add_argument("--expect-sizes", default="",
                        help="comma list of message sizes that must all appear")
    args = parser.parse_args()

    rows = load(args.results, args.match)
    if not rows:
        sys.exit(f"error: no fig9a_stability-*.csv with a SyCCL number under {args.results}")

    by_size: dict[int, list[float]] = {}
    for row in rows:
        by_size.setdefault(row["size"], []).append(row["algbw"])

    summary = []
    for size in sorted(by_size):
        values = by_size[size]
        mean = statistics.mean(values)
        cv = statistics.stdev(values) / mean if len(values) > 1 else float("nan")
        summary.append({"total_message_size": size, "repeats": len(values),
                        "mean_algbw_gbps": f"{mean:.4f}",
                        "cv_percent": "" if len(values) < 2 else f"{100 * cv:.2f}"})

    for row in summary:
        print(row)
    if args.expect_sizes:
        want = {int(s) for s in args.expect_sizes.split(",") if s.strip()}
        got = {row["total_message_size"] for row in summary}
        if want != got:
            missing, extra = sorted(want - got), sorted(got - want)
            sys.exit(f"error: size mismatch — missing {missing}, unexpected {extra}")

    if args.expect_repeats:
        wrong = [row for row in summary if row["repeats"] != args.expect_repeats]
        if wrong:
            sys.exit(f"error: expected {args.expect_repeats} repeats per size, got "
                     f"{[(row['total_message_size'], row['repeats']) for row in wrong]}; "
                     "stale per-repeat CSVs are probably mixed in")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
        print(f"wrote {args.output}")

    if any(row["repeats"] < 2 for row in summary):
        print("note: a coefficient of variation needs at least two repeats "
              "(set LLM_CCL_REPEATS)", file=sys.stderr)

    if args.plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            sys.exit("error: --plot requested but matplotlib is not installed")
        sizes = [row["total_message_size"] for row in summary]
        means = [float(row["mean_algbw_gbps"]) for row in summary]
        fig, ax = plt.subplots(figsize=(4.2, 3.0))
        ax.plot(sizes, means, marker="o", color="#1f4e79")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("total message size (B)")
        ax.set_ylabel("mean AlgBW (GB/s)")
        ax.set_title("Fig. 9(a) reproduction")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=200)
        print(f"wrote {args.plot}", file=sys.stderr)


if __name__ == "__main__":
    main()
