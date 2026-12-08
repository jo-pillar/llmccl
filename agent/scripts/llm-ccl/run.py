#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

AGENT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = AGENT_ROOT.parent
if str(AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_ROOT))

from llm_ccl.preparation import prepare_bundle
from llm_ccl.project_loader import discover_projects
from llm_ccl.nccl_baseline import BASELINE_ALGORITHMS, write_nccl_baseline_report
from llm_ccl.reporting import write_report
from llm_ccl.selection import select_all
from llm_ccl.syccl_solve import DEFAULT_SYCCL_BIN, solve_all
from llm_ccl.time_to_beat import analyze_time_to_beat


DEFAULT_BUNDLE_ROOT = REPO_ROOT / "runs" / "llm-ccl"
DEFAULT_FLOW_SIM_BIN = (
    AGENT_ROOT
    / "datasets"
    / "syccl"
    / "scheme1_direct_events"
    / "flow-sim-rs"
    / "target"
    / "release"
    / "flow-sim-rs"
)


def search_all(*args, **kwargs):
    from llm_ccl.searching import search_all as impl

    return impl(*args, **kwargs)


def resim_selected(*args, **kwargs):
    from llm_ccl.resim import resim_selected as impl

    return impl(*args, **kwargs)


def _add_search_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", required=True)
    parser.add_argument("--jobs", type=int, default=1, help="number of cases searched concurrently")
    parser.add_argument("--max-generations", type=int, default=400)
    parser.add_argument("--k-candidates", type=int, default=4)
    parser.add_argument("--eval-concurrency", type=int, default=8)
    parser.add_argument("--gen-concurrency", type=int, default=4)
    parser.add_argument("--llm-policy-pool-size", type=int, default=100)
    parser.add_argument("--flow-sim-bin", type=Path, default=DEFAULT_FLOW_SIM_BIN)
    parser.add_argument("--search-timeout", type=float)
    parser.add_argument("--api-base")
    parser.add_argument("--api-key")
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--disable-reflection", action="store_true", help="disable reflection in LLM search")
    parser.add_argument("--disable-failure-patterns", action="store_true", help="disable failure-pattern prompt feedback")
    parser.add_argument("--disable-profile-data", action="store_true", help="hide flow-sim profile data from LLM feedback")
    parser.add_argument(
        "--llm-elite-auto-accept",
        action="store_true",
        help="add every non-duplicate llm_elite batch winner without LLM add/replace/reject curation",
    )
    parser.add_argument("--restart-every-n", type=int, help="override SimpleTES chain restart period")
    parser.add_argument(
        "--ablation-full-history",
        action="store_true",
        help="max out llm_elite pool, disable elite curation, and disable chain restart during search",
    )
    parser.add_argument(
        "--ablation-score-only-feedback",
        action="store_true",
        help="LLM feedback sees scores only: disable failure patterns, profile data, and reflection",
    )


def _logical_rounds(max_generations: int, k_candidates: int) -> int:
    return max(1, (max(0, max_generations) + max(1, k_candidates) - 1) // max(1, k_candidates))


def _search(bundle: Path, args: argparse.Namespace) -> None:
    extra: list[str] = []
    for flag, value in (
        ("--api-base", args.api_base),
        ("--api-key", args.api_key),
        ("--max-tokens", args.max_tokens),
    ):
        if value is not None:
            extra.extend((flag, str(value)))

    llm_policy_pool_size = args.llm_policy_pool_size
    restart_every_n = args.restart_every_n
    if args.ablation_full_history:
        llm_policy_pool_size = max(llm_policy_pool_size, args.max_generations + 1)
        if restart_every_n is None:
            restart_every_n = _logical_rounds(args.max_generations, args.k_candidates) + 1

    disable_reflection = args.disable_reflection or args.ablation_score_only_feedback
    disable_failure_patterns = args.disable_failure_patterns or args.ablation_score_only_feedback
    disable_profile_data = args.disable_profile_data or args.ablation_score_only_feedback
    llm_elite_auto_accept = args.llm_elite_auto_accept or args.ablation_full_history

    search_all(
        bundle,
        model=args.model,
        jobs=args.jobs,
        max_generations=args.max_generations,
        k_candidates=args.k_candidates,
        eval_concurrency=args.eval_concurrency,
        gen_concurrency=args.gen_concurrency,
        llm_policy_pool_size=llm_policy_pool_size,
        flow_sim_bin=args.flow_sim_bin,
        timeout=args.search_timeout,
        disable_reflection=disable_reflection,
        disable_failure_patterns=disable_failure_patterns,
        disable_profile_data=disable_profile_data,
        llm_elite_auto_accept=llm_elite_auto_accept,
        restart_every_n=restart_every_n,
        extra_args=extra,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="LLM-CCL: prepare, search all cases, select each best, then resim once at the end"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("projects", help="list available experiment projects")

    prepare = sub.add_parser("prepare", help="render a new experiment bundle")
    prepare.add_argument("project")
    prepare.add_argument("--bundle-root", type=Path, default=DEFAULT_BUNDLE_ROOT)
    prepare.add_argument("--launch-id", default=f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}")
    prepare.add_argument("--case", action="append", dest="cases")

    search = sub.add_parser("search", help="search every unfinished case")
    search.add_argument("bundle", type=Path)
    _add_search_args(search)

    select = sub.add_parser("select", help="select the fastest valid candidate per case")
    select.add_argument("bundle", type=Path)

    syccl_solve = sub.add_parser("syccl-solve", help="run the original SyCCL solver on every case config")
    syccl_solve.add_argument("bundle", type=Path)
    syccl_solve.add_argument("--synthesize-bin", type=Path, default=DEFAULT_SYCCL_BIN)
    syccl_solve.add_argument(
        "--syccl-config-template",
        type=Path,
        help="JSON config template to use when generating per-case SyCCL solve configs",
    )
    syccl_solve.add_argument("--jobs", type=int, default=1, help="number of SyCCL cases solved concurrently")
    syccl_solve.add_argument("--syccl-threads", type=int, help="threads used internally by each SyCCL process")
    syccl_solve.add_argument("--syccl-timeout", type=float)

    resim = sub.add_parser("resim", help="resim selected best candidates after all searches finish")
    resim.add_argument("bundle", type=Path)
    resim.add_argument("--synthesize-bin", type=Path, default=DEFAULT_SYCCL_BIN)
    resim.add_argument("--flow-sim-bin", type=Path, default=DEFAULT_FLOW_SIM_BIN)
    resim.add_argument("--resim-timeout", type=float)

    report = sub.add_parser("report", help="write JSON and CSV reports")
    report.add_argument("bundle", type=Path)

    nccl_baseline = sub.add_parser("nccl-baseline", help="simulate NCCL-like ring/tree baselines")
    nccl_baseline.add_argument("bundle", type=Path)
    nccl_baseline.add_argument("--flow-sim-bin", type=Path, default=DEFAULT_FLOW_SIM_BIN)
    nccl_baseline.add_argument(
        "--algorithm",
        action="append",
        choices=BASELINE_ALGORITHMS,
        dest="algorithms",
        help="baseline algorithm to run; may be repeated; defaults to ring and tree",
    )
    nccl_baseline.add_argument("--jobs", type=int, default=1, help="number of FlowSim cases to run concurrently")
    nccl_baseline.add_argument("--baseline-timeout", type=float)
    nccl_baseline.add_argument("--force", action="store_true", help="rerun existing baseline simulations")

    time_to_beat = sub.add_parser(
        "time-to-beat",
        help="resim SyCCL, NCCL, and logged New Best candidates under one SyCCL config",
    )
    time_to_beat.add_argument("bundle", type=Path)
    time_to_beat.add_argument("--flow-sim-bin", type=Path, default=DEFAULT_FLOW_SIM_BIN)
    time_to_beat.add_argument(
        "--case-metadata-csv",
        action="append",
        type=Path,
        default=[],
        help="CSV supplying case_id plus syccl_config and/or syccl_result; may be repeated",
    )
    time_to_beat.add_argument(
        "--algorithm",
        action="append",
        choices=BASELINE_ALGORITHMS,
        dest="algorithms",
        help="NCCL baseline to run; may be repeated; defaults to ring and tree",
    )
    time_to_beat.add_argument("--case", action="append", dest="cases")
    time_to_beat.add_argument("--output-dir", type=Path)
    time_to_beat.add_argument("--flow-sim-timeout", type=float)
    time_to_beat.add_argument("--force", action="store_true", help="rerun cached FlowSim evaluations")

    run = sub.add_parser("run", help="run the complete pipeline in the required order")
    run.add_argument("project")
    run.add_argument("--bundle-root", type=Path, default=DEFAULT_BUNDLE_ROOT)
    run.add_argument("--launch-id", default=f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}")
    run.add_argument("--case", action="append", dest="cases")
    run.add_argument("--synthesize-bin", type=Path, default=DEFAULT_SYCCL_BIN)
    run.add_argument("--resim-timeout", type=float)
    run.add_argument("--with-syccl-solve", action="store_true", help="also solve every case with original SyCCL")
    run.add_argument(
        "--syccl-config-template",
        type=Path,
        help="JSON config template to use when generating per-case SyCCL solve configs",
    )
    run.add_argument("--syccl-jobs", type=int, default=1)
    run.add_argument("--syccl-threads", type=int)
    run.add_argument("--syccl-timeout", type=float)
    _add_search_args(run)
    return parser


def main() -> None:
    args = _parser().parse_args()
    projects = discover_projects()
    if args.command == "projects":
        for name, project in projects.items():
            print(f"{name}\t{len(project.cases)} cases")
        return

    if args.command in {"prepare", "run"}:
        if args.project not in projects:
            raise SystemExit(f"unknown project {args.project!r}; use 'projects' to list choices")
        bundle = prepare_bundle(
            projects[args.project],
            args.bundle_root,
            args.launch_id,
            set(args.cases) if args.cases else None,
        )
        print(bundle)
        if args.command == "prepare":
            return
        _search(bundle, args)
        select_all(bundle)
        resim_selected(
            bundle,
            synthesize_bin=args.synthesize_bin,
            flow_sim_bin=args.flow_sim_bin,
            timeout=args.resim_timeout,
        )
        if args.with_syccl_solve:
            solve_all(
                bundle,
                synthesize_bin=args.synthesize_bin,
                config_template=args.syccl_config_template,
                jobs=args.syccl_jobs,
                timeout=args.syccl_timeout,
                parallel_threads=args.syccl_threads,
            )
        json_path, csv_path = write_report(bundle)
        print(json_path)
        print(csv_path)
        return

    bundle = args.bundle.expanduser().resolve()
    if args.command == "search":
        _search(bundle, args)
    elif args.command == "select":
        select_all(bundle)
    elif args.command == "resim":
        resim_selected(
            bundle,
            synthesize_bin=args.synthesize_bin,
            flow_sim_bin=args.flow_sim_bin,
            timeout=args.resim_timeout,
        )
    elif args.command == "syccl-solve":
        solve_all(
            bundle,
            synthesize_bin=args.synthesize_bin,
            config_template=args.syccl_config_template,
            jobs=args.jobs,
            timeout=args.syccl_timeout,
            parallel_threads=args.syccl_threads,
        )
    elif args.command == "report":
        json_path, csv_path = write_report(bundle)
        print(json_path)
        print(csv_path)
    elif args.command == "nccl-baseline":
        json_path, csv_path = write_nccl_baseline_report(
            bundle,
            flow_sim_bin=args.flow_sim_bin,
            algorithms=args.algorithms,
            jobs=args.jobs,
            timeout=args.baseline_timeout,
            force=args.force,
        )
        print(json_path)
        print(csv_path)
    elif args.command == "time-to-beat":
        json_path, csv_path = analyze_time_to_beat(
            bundle,
            flow_sim_bin=args.flow_sim_bin,
            metadata_csvs=args.case_metadata_csv,
            algorithms=args.algorithms,
            case_ids=set(args.cases) if args.cases else None,
            report_dir=args.output_dir,
            timeout=args.flow_sim_timeout,
            force=args.force,
        )
        print(json_path)
        print(csv_path)


if __name__ == "__main__":
    main()
