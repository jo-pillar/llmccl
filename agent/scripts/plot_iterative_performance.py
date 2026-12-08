#!/usr/bin/env python3
"""Plot best-so-far performance over LLM-CCL search iterations.

The default inputs are the two full 2026-07-20 AllGather experiment runs. Each
case is normalized by its initial solution because the evaluator score depends
on message size and topology. The aggregate is therefore an arithmetic mean of
per-case speedups, with an interquartile band across cases.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNS = (
    REPO_ROOT / "experiments/llm-ccl/h800_multirail/20260720-155743",
    REPO_ROOT / "experiments/llm-ccl/v100_dgx2_clos/20260720-155744",
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / "runs" / "figures"
DEFAULT_MAX_ITERATIONS = 40
FAILURE_SCORE_THRESHOLD = 0.0


@dataclass(frozen=True)
class CaseCurve:
    case_id: str
    run_name: str
    score_file: Path
    normalized_best: np.ndarray


def _score_files(run_dir: Path) -> list[Path]:
    pattern = "cases/*/search/attempt-*/checkpoints/*/instance-*/db_state_*/scores_*.csv"
    files = sorted(run_dir.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No score checkpoints found under {run_dir}")

    # A resumed case can contain several checkpoints. Keep the most complete
    # score table for each case rather than counting the same search twice.
    by_case: dict[str, Path] = {}
    for path in files:
        case_id = path.parts[path.parts.index("cases") + 1]
        current = by_case.get(case_id)
        if current is None or path.stat().st_size > current.stat().st_size:
            by_case[case_id] = path
    return [by_case[case_id] for case_id in sorted(by_case)]


def _load_curve(score_file: Path, run_name: str) -> CaseCurve:
    frame = pd.read_csv(score_file)
    required = {"score", "gen_id"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{score_file} is missing columns: {sorted(missing)}")

    valid = frame[frame["score"] > FAILURE_SCORE_THRESHOLD]
    initial_rows = valid[valid["gen_id"].isna()]
    if initial_rows.empty:
        raise ValueError(f"{score_file} has no valid initial solution")

    generated = valid[valid["gen_id"].notna()].copy()
    if generated.empty:
        raise ValueError(f"{score_file} has no valid generated candidates")

    initial_score = float(initial_rows.iloc[0]["score"])
    last_generation = int(frame["gen_id"].dropna().max())
    best_score = initial_score
    curve = [1.0]

    # Iteration 0 is the initial solution. Search generation g is reported as
    # iteration g + 1, after all candidates from that generation are evaluated.
    for generation in range(last_generation + 1):
        generation_scores = generated.loc[
            generated["gen_id"] == generation, "score"
        ]
        if not generation_scores.empty:
            best_score = max(best_score, float(generation_scores.max()))
        curve.append(best_score / initial_score)

    case_id = score_file.parts[score_file.parts.index("cases") + 1]
    return CaseCurve(
        case_id=case_id,
        run_name=run_name,
        score_file=score_file,
        normalized_best=np.asarray(curve, dtype=float),
    )


def load_curves(run_dirs: list[Path]) -> list[CaseCurve]:
    curves: list[CaseCurve] = []
    for run_dir in run_dirs:
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Experiment run not found: {run_dir}")
        run_name = f"{run_dir.parent.name}/{run_dir.name}"
        curves.extend(_load_curve(path, run_name) for path in _score_files(run_dir))
    return curves


def aggregate_curves(
    curves: list[CaseCurve], max_iterations: int | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    common_iterations = min(len(curve.normalized_best) - 1 for curve in curves)
    if max_iterations is not None:
        if max_iterations < 1:
            raise ValueError("--max-iterations must be positive")
        common_iterations = min(common_iterations, max_iterations)

    values = np.vstack(
        [curve.normalized_best[: common_iterations + 1] for curve in curves]
    )
    iterations = np.arange(common_iterations + 1)
    arithmetic_mean = np.mean(values, axis=0)
    q25, q75 = np.percentile(values, [25, 75], axis=0)
    return iterations, arithmetic_mean, q25, q75, values


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 9,
            "axes.labelsize": 10,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def plot(
    iterations: np.ndarray,
    arithmetic_mean: np.ndarray,
    q25: np.ndarray,
    q75: np.ndarray,
    case_count: int,
    output_dir: Path,
) -> None:
    _configure_matplotlib()
    output_dir.mkdir(parents=True, exist_ok=True)

    line_color = "#087E8B"
    band_color = "#7CC6C8"
    marker_color = "#C65D21"

    fig, ax = plt.subplots(figsize=(6.35, 3.35), constrained_layout=True)
    band = ax.fill_between(
        iterations,
        q25,
        q75,
        color=band_color,
        alpha=0.34,
        linewidth=0,
        label="Interquartile range",
        zorder=1,
    )
    (mean_line,) = ax.plot(
        iterations,
        arithmetic_mean,
        color=line_color,
        linewidth=2.25,
        label="Arithmetic mean",
        zorder=3,
    )
    ax.scatter(
        [iterations[-1]],
        [arithmetic_mean[-1]],
        s=32,
        color=marker_color,
        edgecolor="white",
        linewidth=0.8,
        zorder=4,
    )

    ax.axhline(1.0, color="#69737D", linestyle=(0, (3, 3)), linewidth=1.0, zorder=0)
    ax.text(
        iterations[-1] * 0.015,
        1.0,
        "Initial solution",
        color="#59636D",
        fontsize=8,
        ha="left",
        va="bottom",
    )
    ax.annotate(
        f"{arithmetic_mean[-1]:.2f}x",
        xy=(iterations[-1], arithmetic_mean[-1]),
        xytext=(-7, 11),
        textcoords="offset points",
        color=marker_color,
        fontsize=9,
        fontweight="bold",
        ha="right",
        va="bottom",
    )

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Normalized best performance")
    ax.set_xlim(0, iterations[-1])
    ax.set_ylim(0.6, max(1.0, float(q75.max())) * 1.10)
    tick_interval = 10 if iterations[-1] <= 50 else 20
    x_ticks = list(np.arange(0, iterations[-1] + 1, tick_interval))
    if x_ticks[-1] != iterations[-1]:
        x_ticks.append(int(iterations[-1]))
    ax.set_xticks(x_ticks)
    ax.grid(axis="y", color="#D9DEE3", linewidth=0.7, alpha=0.85)
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3, width=0.8)

    ax.legend(
        handles=[mean_line, band],
        loc="lower right",
        frameon=False,
        handlelength=2.4,
        borderaxespad=0.6,
    )
    ax.text(
        0.985,
        0.95,
        f"n = {case_count} tasks",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        color="#4D5964",
    )

    stem = output_dir / "iterative_performance"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_summary(
    output_dir: Path,
    iterations: np.ndarray,
    arithmetic_mean: np.ndarray,
    q25: np.ndarray,
    q75: np.ndarray,
    values: np.ndarray,
    curves: list[CaseCurve],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "iterative_performance_summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["iteration", "arithmetic_mean", "q25", "q75", "case_count"]
        )
        for row in zip(iterations, arithmetic_mean, q25, q75, strict=True):
            writer.writerow([int(row[0]), row[1], row[2], row[3], len(curves)])

    cases_path = output_dir / "iterative_performance_cases.csv"
    with cases_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["run", "case_id", "initial_normalized", "final_speedup", "score_file"]
        )
        for curve, case_values in zip(curves, values, strict=True):
            writer.writerow(
                [
                    curve.run_name,
                    curve.case_id,
                    case_values[0],
                    case_values[-1],
                    curve.score_file.relative_to(REPO_ROOT),
                ]
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot normalized best-so-far performance over search iterations."
    )
    parser.add_argument(
        "--run",
        action="append",
        type=Path,
        dest="runs",
        help="Experiment run directory; repeat to aggregate several runs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=DEFAULT_MAX_ITERATIONS,
        help=f"Truncate all curves to this iteration (default: {DEFAULT_MAX_ITERATIONS}).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_dirs = [path.resolve() for path in (args.runs or DEFAULT_RUNS)]
    curves = load_curves(run_dirs)
    iterations, arithmetic_mean, q25, q75, values = aggregate_curves(
        curves, args.max_iterations
    )
    output_dir = args.output_dir.resolve()
    plot(iterations, arithmetic_mean, q25, q75, len(curves), output_dir)
    write_summary(
        output_dir, iterations, arithmetic_mean, q25, q75, values, curves
    )

    print(
        f"Wrote iterative performance figure for {len(curves)} cases to {output_dir}"
    )
    print(
        f"Arithmetic-mean speedup: {arithmetic_mean[0]:.2f}x -> "
        f"{arithmetic_mean[-1]:.2f}x over {iterations[-1]} iterations"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
