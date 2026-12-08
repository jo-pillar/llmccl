#!/usr/bin/env python3
"""Plot best-score updates for the Fig. 13(a) experiment.

Each ``search.log`` records ``New best score: <float> at chain ...`` lines in
arrival order. This script turns them into a best-so-far curve per case,
normalizes each curve by its initial value (the paper's 1.00x at iteration 0),
and aggregates the mean and interquartile range across cases.

Usage:
    fig11a_curve.py runs/llm-ccl/h800_multirail/fig9-h800 \
        --output results/fig11a.csv --plot results/fig11a.png
"""

from __future__ import annotations

import argparse
import csv
import glob
import re
import statistics
import sys
from pathlib import Path

INITIAL = re.compile(r"Initial score:\s*(-?[0-9]+(?:\.[0-9]+)?)")
SCORE = re.compile(r"New best score:\s*(-?[0-9]+(?:\.[0-9]+)?)")


def curves(bundle: Path, case_filter: str) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    pattern = bundle / "cases" / "*" / "search" / "attempt-*" / "search.log"
    for log in sorted(glob.glob(str(pattern))):
        case = Path(log).parent.parent.parent.name
        if case_filter and case_filter not in case:
            continue
        try:
            text = Path(log).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        # Iteration 0 is the initial program; SimpleTES only logs "New best score"
        # when a candidate beats it, so the two lines must be combined.
        initial = INITIAL.search(text)
        scores = [float(m.group(1)) for m in SCORE.finditer(text)]
        if initial is None and not scores:
            continue
        base = float(initial.group(1)) if initial else scores[0]
        # A negative score is an evaluator failure sentinel, not a baseline.
        if base <= 0:
            continue
        best, series = base, [base]
        for score in scores:
            best = max(best, score)
            series.append(best)
        out[f"{bundle}::{case}"] = [value / base for value in series]
    return out


def quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q
    low, high = int(pos), min(int(pos) + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def aggregate(curves: dict[str, list[float]]) -> list[dict]:
    if not curves:
        sys.exit("error: no search logs matched; run the search first, "
                 "or relax --case-filter")
    # Pad shorter curves with their last value instead of truncating to the
    # shortest: one flat task must not hide every improvement in the others.
    depth = max(len(series) for series in curves.values())
    padded = {k: v + [v[-1]] * (depth - len(v)) for k, v in curves.items()}
    if depth == 1:
        print("note: every case is flat at its initial score; the curve has one point",
              file=sys.stderr)
    rows = []
    for i in range(depth):
        values = [series[i] for series in padded.values()]
        rows.append({
            "iteration": i,
            "mean": round(statistics.mean(values), 4),
            "q1": round(quantile(values, 0.25), 4),
            "q3": round(quantile(values, 0.75), 4),
            "n": len(values),
        })
    return rows


def plot(rows: list[dict], path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        sys.exit("error: --plot requested but matplotlib is not installed")
    xs = [row["iteration"] for row in rows]
    mean = [row["mean"] for row in rows]
    q1 = [row["q1"] for row in rows]
    q3 = [row["q3"] for row in rows]
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    ax.plot(xs, mean, color="#1f4e79", linewidth=1.8, marker="o", label="mean")
    ax.fill_between(xs, q1, q3, color="#1f4e79", alpha=0.18, linewidth=0, label="IQR")
    if len(rows) == 1:
        # A single point has no extent; give the axes a readable window.
        ax.set_xlim(-0.5, 0.5)
        ax.set_ylim(0.5, 1.5)
    ax.set_xlabel("best-score update")
    ax.set_ylabel("best-so-far score\n(normalized to initial)")
    ax.set_title(f"Fig. 13(a) search trace (n={rows[0]['n']} cases)")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    print(f"wrote {path}", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bundles", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, help="CSV destination")
    parser.add_argument("--plot", type=Path, help="PNG destination")
    parser.add_argument("--case-filter", default="-allgather-",
                        help="substring a case id must contain (default: -allgather-)")
    args = parser.parse_args()

    merged: dict[str, list[float]] = {}
    for raw in args.bundles:
        bundle = raw.expanduser().resolve()
        found = curves(bundle, args.case_filter)
        if not found:
            print(f"warning: no matching search logs in {bundle}", file=sys.stderr)
        merged.update(found)

    rows = aggregate(merged)
    print(f"cases: {rows[0]['n']}  iterations: {len(rows)}  "
          f"final mean: {rows[-1]['mean']:.2f}x", file=sys.stderr)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {args.output}", file=sys.stderr)

    if args.plot:
        plot(rows, args.plot)


if __name__ == "__main__":
    main()
