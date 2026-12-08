from __future__ import annotations

import csv
import json
import math
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterable

from .nccl_baseline import BASELINE_ALGORITHMS, generate_baseline_sketch


Runner = Callable[..., int]
FLOW_CONFIG_KEYS = ("coll", "hosts", "topo", "host_links", "link_spec")
_CLOCK_RE = re.compile(r"\((?P<clock>\d{2}:\d{2}:\d{2})\)")
_NEW_BEST_RE = re.compile(
    r"New best score:\s*"
    r"(?P<score>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
    r".*?node:\s*(?P<node>[0-9a-fA-F]+)"
)
_EVAL_DIR_RE = re.compile(r"^eval_(?P<date>\d{8})-(?P<clock>\d{6})_")


@dataclass(frozen=True)
class NewBestEvent:
    line_number: int
    score: float
    score_text: str
    node_prefix: str
    occurred_at: datetime
    search_elapsed_seconds: float
    attempt_elapsed_seconds: float | None


@dataclass(frozen=True)
class EvalArtifact:
    score: float
    started_at: datetime
    eval_dir: Path
    sketch: Path


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _positive_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    parsed = float(value)
    return parsed if parsed > 0 and math.isfinite(parsed) else None


def _parse_started_at(value: object) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _clock(value: str) -> time:
    return datetime.strptime(value, "%H:%M:%S").time()


def parse_new_best_log(
    log_path: Path,
    *,
    attempt_started_at: datetime | None,
) -> tuple[datetime | None, list[NewBestEvent]]:
    """Parse New Best milestones and derive elapsed wall time from the log itself.

    SimpleTES only writes HH:MM:SS on these lines.  The attempt timestamp supplies
    the initial date; a clock moving backwards by more than twelve hours is treated
    as a midnight rollover.  Elapsed search time starts at the first timestamped
    log line, excluding time spent waiting in ``search_all``'s worker queue.
    """

    if not log_path.is_file():
        return None, []

    anchor = attempt_started_at or datetime.fromtimestamp(
        log_path.stat().st_mtime,
        tz=timezone.utc,
    )
    tz = anchor.tzinfo or timezone.utc
    current_date = anchor.date()
    previous: datetime | None = None
    log_started_at: datetime | None = None
    events: list[NewBestEvent] = []

    with log_path.open(encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, start=1):
            clock_match = _CLOCK_RE.search(line)
            if clock_match is None:
                continue
            stamped = datetime.combine(current_date, _clock(clock_match.group("clock")), tzinfo=tz)
            if previous is None:
                # The process can sit in the case-worker queue for hours.  Pick the
                # first occurrence of this wall clock that is not before allocation.
                while stamped < anchor - timedelta(seconds=1):
                    stamped += timedelta(days=1)
                current_date = stamped.date()
                log_started_at = stamped
            elif stamped + timedelta(hours=12) < previous:
                stamped += timedelta(days=1)
                current_date = stamped.date()
            previous = stamped

            best_match = _NEW_BEST_RE.search(line)
            if best_match is None or log_started_at is None:
                continue
            score_text = best_match.group("score")
            events.append(
                NewBestEvent(
                    line_number=line_number,
                    score=float(score_text),
                    score_text=score_text,
                    node_prefix=best_match.group("node"),
                    occurred_at=stamped,
                    search_elapsed_seconds=(stamped - log_started_at).total_seconds(),
                    attempt_elapsed_seconds=(
                        (stamped - attempt_started_at).total_seconds()
                        if attempt_started_at is not None
                        else None
                    ),
                )
            )
    return log_started_at, events


def _load_json_object(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return payload


def _resolve_manifest_path(eval_dir: Path, raw: object) -> Path | None:
    if not isinstance(raw, str) or not raw:
        return None
    path = Path(raw)
    return path if path.is_absolute() else eval_dir / path


def _best_manifest_sketch(eval_dir: Path) -> Path | None:
    manifest_path = eval_dir / "flow-sim-manifest.json"
    if manifest_path.is_file():
        try:
            manifest = _load_json_object(manifest_path)
        except (OSError, json.JSONDecodeError, ValueError):
            manifest = {}
        cases = manifest.get("cases")
        best: tuple[float, Path] | None = None
        if isinstance(cases, list):
            for item in cases:
                if not isinstance(item, dict):
                    continue
                output = _resolve_manifest_path(eval_dir, item.get("rust_output"))
                name = item.get("name")
                if output is None or not isinstance(name, str) or not output.is_file():
                    continue
                try:
                    time_us = _positive_float(_load_json_object(output).get("time_us"))
                except (OSError, json.JSONDecodeError, ValueError):
                    continue
                sketch = eval_dir / "flow-sim-inputs" / name / "candidate-sketch.json"
                if time_us is None or not sketch.is_file():
                    continue
                if best is None or time_us < best[0]:
                    best = (time_us, sketch)
        if best is not None:
            return best[1]

    sketches = sorted((eval_dir / "flow-sim-inputs").glob("*/candidate-sketch.json"))
    return sketches[0] if len(sketches) == 1 else None


def _eval_started_at(eval_dir: Path, tz) -> datetime | None:
    match = _EVAL_DIR_RE.match(eval_dir.name)
    if match is None:
        return None
    parsed = datetime.strptime(
        f"{match.group('date')}{match.group('clock')}",
        "%Y%m%d%H%M%S",
    )
    return parsed.replace(tzinfo=tz)


def discover_eval_artifacts(attempt_dir: Path, *, tz=timezone.utc) -> list[EvalArtifact]:
    root = attempt_dir / "eval_artifacts" / "scheme1_direct_events"
    artifacts: list[EvalArtifact] = []
    for metrics_path in sorted(root.glob("*/metrics.json")):
        try:
            metrics = _load_json_object(metrics_path)
        except (OSError, json.JSONDecodeError, ValueError):
            continue
        score = _positive_float(metrics.get("combined_score"))
        started_at = _eval_started_at(metrics_path.parent, tz)
        sketch = _best_manifest_sketch(metrics_path.parent)
        if score is None or started_at is None or sketch is None:
            continue
        artifacts.append(
            EvalArtifact(
                score=score,
                started_at=started_at,
                eval_dir=metrics_path.parent,
                sketch=sketch,
            )
        )
    return sorted(artifacts, key=lambda item: (item.started_at, str(item.eval_dir)))


def match_new_best_artifacts(
    events: Iterable[NewBestEvent],
    artifacts: Iterable[EvalArtifact],
) -> list[EvalArtifact | None]:
    remaining = list(artifacts)
    matches: list[EvalArtifact | None] = []
    for event in events:
        candidates = [item for item in remaining if f"{item.score:.6f}" == event.score_text]
        if not candidates:
            matches.append(None)
            continue
        selected = min(
            candidates,
            key=lambda item: (
                item.started_at > event.occurred_at,
                abs((event.occurred_at - item.started_at).total_seconds()),
                str(item.eval_dir),
            ),
        )
        remaining.remove(selected)
        matches.append(selected)
    return matches


def _subprocess_runner(command, *, cwd, log_path, timeout) -> int:
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(
            command,
            cwd=cwd,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
    return completed.returncode


def _run(
    runner: Runner,
    command: list[str],
    *,
    cwd: Path,
    log_path: Path,
    timeout: float | None,
) -> int:
    try:
        return runner(command, cwd=cwd, log_path=log_path, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        log_path.write_text(f"flow-sim timed out: {exc}\n", encoding="utf-8")
        return 124
    except Exception as exc:
        log_path.write_text(f"flow-sim failed before completion: {exc}\n", encoding="utf-8")
        return 1


def _path_signature(path: Path) -> dict[str, object]:
    resolved = path.expanduser().resolve()
    try:
        stat = resolved.stat()
    except OSError:
        return {"path": str(resolved), "exists": False}
    return {
        "path": str(resolved),
        "exists": True,
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def _cache_payload(kind: str, config: Path, input_path: Path, flow_sim_bin: Path) -> dict:
    return {
        "schema_version": 1,
        "kind": kind,
        "config": _path_signature(config),
        "input": _path_signature(input_path),
        "flow_sim_bin": _path_signature(flow_sim_bin),
    }


def _log_tail(path: Path, limit: int = 1000) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return text[-limit:].strip()


def _run_cached(
    *,
    kind: str,
    command: list[str],
    config: Path,
    input_path: Path,
    flow_sim_bin: Path,
    output_path: Path,
    log_path: Path,
    meta_path: Path,
    cwd: Path,
    timeout: float | None,
    force: bool,
    runner: Runner,
    parser: Callable[[Path], dict],
) -> tuple[dict | None, str]:
    expected = _cache_payload(kind, config, input_path, flow_sim_bin)
    if not force and output_path.is_file() and meta_path.is_file():
        try:
            if _load_json_object(meta_path) == expected:
                return parser(output_path), ""
        except (OSError, json.JSONDecodeError, ValueError, KeyError):
            pass

    output_path.parent.mkdir(parents=True, exist_ok=True)
    status = _run(runner, command, cwd=cwd, log_path=log_path, timeout=timeout)
    if status != 0:
        return None, f"flow-sim exit code {status}: {_log_tail(log_path)}"
    if not output_path.is_file():
        return None, "flow-sim succeeded but did not write its output"
    try:
        parsed = parser(output_path)
    except (OSError, json.JSONDecodeError, ValueError, KeyError) as exc:
        return None, f"invalid flow-sim output: {exc}"
    meta_path.write_text(json.dumps(expected, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return parsed, ""


def _parse_syccl_flow_output(path: Path) -> dict:
    payload = _load_json_object(path)
    solutions = payload.get("solutions")
    if not isinstance(solutions, list) or not solutions:
        raise ValueError("SyCCL flow-sim output has no solutions")
    valid: list[tuple[float, int]] = []
    for solution in solutions:
        if not isinstance(solution, dict):
            continue
        time_us = _positive_float(solution.get("rust_time_us"))
        index = solution.get("solution_index")
        if time_us is not None and isinstance(index, int) and not isinstance(index, bool):
            valid.append((time_us, index))
    if not valid:
        raise ValueError("SyCCL flow-sim output has no positive finite rust_time_us")
    time_us, index = min(valid)
    return {
        "time_us": time_us,
        "solution_index": index,
        "solution_count": len(valid),
    }


def _parse_sketch_flow_output(path: Path) -> dict:
    payload = _load_json_object(path)
    time_us = _positive_float(payload.get("time_us"))
    if time_us is None:
        raise ValueError("sketch flow-sim output has no positive finite time_us")
    return {"time_us": time_us}


def _successful_baseline(parsed: dict, *, coll_byte: float, output_path: Path) -> dict:
    time_us = float(parsed["time_us"])
    return {
        "status": "succeeded",
        "time_us": time_us,
        "score": coll_byte / time_us,
        "output": str(output_path),
        **{key: value for key, value in parsed.items() if key != "time_us"},
    }


def _simulate_syccl(
    *,
    config: Path,
    result: Path,
    flow_sim_bin: Path,
    output_dir: Path,
    coll_byte: float,
    cwd: Path,
    timeout: float | None,
    force: bool,
    runner: Runner,
) -> dict:
    output_path = output_dir / "flow-sim.json"
    parsed, reason = _run_cached(
        kind="syccl-schedule",
        command=[
            str(flow_sim_bin),
            "simulate",
            "--config",
            str(config),
            "--translated",
            str(result),
            "--output",
            str(output_path),
        ],
        config=config,
        input_path=result,
        flow_sim_bin=flow_sim_bin,
        output_path=output_path,
        log_path=output_dir / "flow-sim.log",
        meta_path=output_dir / "flow-sim.meta.json",
        cwd=cwd,
        timeout=timeout,
        force=force,
        runner=runner,
        parser=_parse_syccl_flow_output,
    )
    if parsed is None:
        return {"status": "failed", "reason": reason}
    return _successful_baseline(parsed, coll_byte=coll_byte, output_path=output_path)


def _simulate_sketch(
    *,
    kind: str,
    config: Path,
    sketch: Path,
    flow_sim_bin: Path,
    output_dir: Path,
    coll_byte: float,
    cwd: Path,
    timeout: float | None,
    force: bool,
    runner: Runner,
) -> dict:
    output_path = output_dir / "flow-sim.json"
    parsed, reason = _run_cached(
        kind=kind,
        command=[
            str(flow_sim_bin),
            "simulate-sketch",
            "--config",
            str(config),
            "--sketch",
            str(sketch),
            "--output",
            str(output_path),
        ],
        config=config,
        input_path=sketch,
        flow_sim_bin=flow_sim_bin,
        output_path=output_path,
        log_path=output_dir / "flow-sim.log",
        meta_path=output_dir / "flow-sim.meta.json",
        cwd=cwd,
        timeout=timeout,
        force=force,
        runner=runner,
        parser=_parse_sketch_flow_output,
    )
    if parsed is None:
        return {"status": "failed", "reason": reason}
    return _successful_baseline(parsed, coll_byte=coll_byte, output_path=output_path)


def _resolve_csv_path(csv_path: Path, raw: str) -> Path:
    path = Path(raw).expanduser()
    return path.resolve() if path.is_absolute() else (csv_path.parent / path).resolve()


def load_case_metadata(csv_paths: Iterable[Path]) -> dict[str, dict[str, str]]:
    """Merge case metadata from existing comparison CSVs.

    Supported config column: ``syccl_config``.  Supported result columns:
    ``syccl_result`` and the older ``syccl_baseline``.  This lets the command
    join the existing config-baseline CSV with the inventory CSV by case_id.
    """

    merged: dict[str, dict[str, str]] = {}
    for raw_csv_path in csv_paths:
        csv_path = raw_csv_path.expanduser().resolve()
        with csv_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                case_id = row.get("case_id", "").strip()
                if not case_id:
                    continue
                item = merged.setdefault(case_id, {})
                if row.get("platform"):
                    item["platform"] = row["platform"].strip()
                for source, target in (
                    ("syccl_config", "config"),
                    ("syccl_result", "result"),
                    ("syccl_baseline", "result"),
                ):
                    value = row.get(source, "").strip()
                    if not value:
                        continue
                    candidate = _resolve_csv_path(csv_path, value)
                    current = Path(item[target]) if target in item else None
                    if current is None or candidate.is_file() or not current.is_file():
                        item[target] = str(candidate)
    return merged


def _bundle_path(bundle: Path, raw: object) -> Path | None:
    if not isinstance(raw, str) or not raw:
        return None
    path = Path(raw).expanduser()
    return path.resolve() if path.is_absolute() else (bundle / path).resolve()


def _attempt_log_path(attempt_dir: Path) -> Path | None:
    candidates = [attempt_dir / "search.log"]
    candidates.extend(sorted((attempt_dir / "checkpoints").glob("*/*/run.log")))
    existing = [path for path in candidates if path.is_file()]
    # Older timed-out runs can leave search.log as a sparse, mostly-NUL file,
    # while SimpleTES's checkpoint run.log remains complete.  Prefer allocated
    # blocks over logical size so a sparse file does not win by a few bytes.
    return (
        max(
            existing,
            key=lambda path: (path.stat().st_blocks, path.stat().st_size, str(path)),
        )
        if existing
        else None
    )


def _case_inputs(
    bundle: Path,
    case_id: str,
    case: dict,
    metadata: dict[str, dict[str, str]],
) -> tuple[Path | None, Path | None, str]:
    external = metadata.get(case_id, {})
    config = Path(external["config"]) if external.get("config") else None
    result = Path(external["result"]) if external.get("result") else None
    platform = external.get("platform", "")

    solve = case.get("syccl_solve")
    if not isinstance(solve, dict):
        solve = {}
    case_dir = bundle / "cases" / case_id
    if config is None:
        config = _bundle_path(bundle, solve.get("config"))
    if config is None and (case_dir / "syccl-solve" / "config.json").is_file():
        config = (case_dir / "syccl-solve" / "config.json").resolve()
    if result is None:
        result = _bundle_path(bundle, solve.get("output"))
    if result is None and (case_dir / "syccl-solve" / "result.json").is_file():
        result = (case_dir / "syccl-solve" / "result.json").resolve()
    return config, result, platform


def _selected_attempt(bundle: Path, case: dict) -> tuple[str, Path, datetime | None] | None:
    search = case.get("search")
    if not isinstance(search, dict):
        return None
    attempts = search.get("attempts")
    if not isinstance(attempts, list):
        return None
    selection = case.get("selection")
    wanted = selection.get("attempt_id") if isinstance(selection, dict) else None
    if not isinstance(wanted, str):
        latest = search.get("latest_successful_attempt")
        wanted = latest if isinstance(latest, str) else None
    ordered = [item for item in attempts if isinstance(item, dict)]
    if wanted is not None:
        ordered = sorted(ordered, key=lambda item: item.get("id") != wanted)
    else:
        ordered = list(reversed(ordered))
    for attempt in ordered:
        attempt_id = attempt.get("id")
        path = _bundle_path(bundle, attempt.get("path"))
        if not isinstance(attempt_id, str) or path is None:
            continue
        log_path = _attempt_log_path(path)
        if log_path is not None:
            return attempt_id, path, _parse_started_at(attempt.get("started_at"))
    return None


def _config_differences(search_config: Path, syccl_config: dict) -> list[str]:
    try:
        search = _load_json_object(search_config)
    except (OSError, json.JSONDecodeError, ValueError):
        return ["search_config_unreadable"]
    return [key for key in FLOW_CONFIG_KEYS if search.get(key) != syccl_config.get(key)]


def _event_row(event: NewBestEvent, artifact: EvalArtifact | None) -> dict:
    return {
        "line_number": event.line_number,
        "node_prefix": event.node_prefix,
        "logged_score": event.score,
        "occurred_at": event.occurred_at.isoformat(),
        "search_elapsed_seconds": event.search_elapsed_seconds,
        "attempt_elapsed_seconds": event.attempt_elapsed_seconds,
        "eval_dir": str(artifact.eval_dir) if artifact is not None else "",
        "sketch": str(artifact.sketch) if artifact is not None else "",
    }


def _first_exceed(events: list[dict], baseline: dict) -> dict:
    if baseline.get("status") != "succeeded":
        return {
            "status": "baseline_unavailable",
            "reason": baseline.get("reason", baseline.get("status", "missing")),
        }
    threshold = float(baseline["score"])
    for event in events:
        score = event.get("canonical_score")
        if isinstance(score, (int, float)) and math.isfinite(float(score)) and float(score) > threshold:
            return {
                "status": "exceeded",
                "baseline_score": threshold,
                "node_prefix": event["node_prefix"],
                "logged_score": event["logged_score"],
                "canonical_score": score,
                "canonical_time_us": event["canonical_time_us"],
                "occurred_at": event["occurred_at"],
                "search_elapsed_seconds": event["search_elapsed_seconds"],
                "attempt_elapsed_seconds": event["attempt_elapsed_seconds"],
                "line_number": event["line_number"],
            }
    return {"status": "not_exceeded", "baseline_score": threshold}


def _write_reports(bundle: Path, report: dict, report_dir: Path) -> tuple[Path, Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "time_to_beat.json"
    csv_path = report_dir / "time_to_beat.csv"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    fieldnames = [
        "case_id",
        "platform",
        "gpu_count",
        "collective",
        "total_message_size",
        "attempt_id",
        "baseline",
        "baseline_source",
        "baseline_status",
        "baseline_time_us",
        "baseline_score",
        "first_exceed_status",
        "first_exceed_search_seconds",
        "first_exceed_attempt_seconds",
        "first_exceed_at",
        "node_prefix",
        "logged_score",
        "canonical_score",
        "canonical_time_us",
        "syccl_config",
        "search_log",
    ]
    rows: list[dict] = []
    for case in report["cases"]:
        baseline_items = dict(case["baselines"])
        strongest_nccl = case.get("strongest_nccl_baseline")
        if isinstance(strongest_nccl, dict):
            baseline_items["best_nccl"] = strongest_nccl
        strongest = case.get("strongest_baseline")
        if isinstance(strongest, dict):
            baseline_items["best_available"] = strongest
        for name, baseline in baseline_items.items():
            first = case["first_exceeds"].get(name, {})
            rows.append(
                {
                    "case_id": case["case_id"],
                    "platform": case["platform"],
                    "gpu_count": case["gpu_count"],
                    "collective": case["collective"],
                    "total_message_size": case["total_message_size"],
                    "attempt_id": case["attempt_id"],
                    "baseline": name,
                    "baseline_source": baseline.get("source", name),
                    "baseline_status": baseline.get("status", "missing"),
                    "baseline_time_us": baseline.get("time_us"),
                    "baseline_score": baseline.get("score"),
                    "first_exceed_status": first.get("status", "missing"),
                    "first_exceed_search_seconds": first.get("search_elapsed_seconds"),
                    "first_exceed_attempt_seconds": first.get("attempt_elapsed_seconds"),
                    "first_exceed_at": first.get("occurred_at"),
                    "node_prefix": first.get("node_prefix"),
                    "logged_score": first.get("logged_score"),
                    "canonical_score": first.get("canonical_score"),
                    "canonical_time_us": first.get("canonical_time_us"),
                    "syccl_config": case["syccl_config"],
                    "search_log": case["search_log"],
                }
            )
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return json_path, csv_path


def analyze_time_to_beat(
    bundle: Path,
    *,
    flow_sim_bin: Path,
    metadata_csvs: Iterable[Path] = (),
    algorithms: Iterable[str] | None = None,
    case_ids: set[str] | None = None,
    report_dir: Path | None = None,
    timeout: float | None = None,
    force: bool = False,
    runner: Runner = _subprocess_runner,
) -> tuple[Path, Path]:
    """Evaluate baselines and New Best milestones under one SyCCL config."""

    bundle = bundle.expanduser().resolve()
    flow_sim_bin = flow_sim_bin.expanduser().resolve()
    report_dir = (
        report_dir.expanduser().resolve()
        if report_dir is not None
        else bundle / "reports"
    )
    artifact_root = report_dir / "time-to-beat-artifacts"
    metadata = load_case_metadata(metadata_csvs)
    manifest = _load_json_object(bundle / "manifest.json")
    selected_algorithms = tuple(algorithms or BASELINE_ALGORITHMS)
    unknown = sorted(set(selected_algorithms) - set(BASELINE_ALGORITHMS))
    if unknown:
        raise ValueError(f"unknown NCCL baseline algorithms: {unknown}")

    case_reports: list[dict] = []
    for case_id, case in sorted(manifest.get("cases", {}).items()):
        if case_ids is not None and case_id not in case_ids:
            continue
        if not isinstance(case, dict):
            continue
        config_path, syccl_result, platform = _case_inputs(bundle, case_id, case, metadata)
        attempt_info = _selected_attempt(bundle, case)
        attempt_id = ""
        attempt_dir: Path | None = None
        attempt_started_at: datetime | None = None
        search_log: Path | None = None
        log_started_at: datetime | None = None
        new_best: list[NewBestEvent] = []
        if attempt_info is not None:
            attempt_id, attempt_dir, attempt_started_at = attempt_info
            search_log = _attempt_log_path(attempt_dir)
            if search_log is not None:
                log_started_at, new_best = parse_new_best_log(
                    search_log,
                    attempt_started_at=attempt_started_at,
                )

        base_case = {
            "case_id": case_id,
            "platform": platform,
            "gpu_count": case.get("gpu_count"),
            "collective": case.get("collective", ""),
            "total_message_size": case.get("total_message_size"),
            "attempt_id": attempt_id,
            "attempt_started_at": attempt_started_at.isoformat() if attempt_started_at else "",
            "log_started_at": log_started_at.isoformat() if log_started_at else "",
            "search_log": str(search_log) if search_log is not None else "",
            "syccl_config": str(config_path) if config_path is not None else "",
            "syccl_result": str(syccl_result) if syccl_result is not None else "",
            "config_differences": [],
            "baselines": {},
            "new_best_events": [],
            "first_exceeds": {},
        }
        if config_path is None or not config_path.is_file():
            reason = "SyCCL config is missing"
            base_case["baselines"] = {
                "syccl": {"status": "missing", "reason": reason},
                **{
                    f"nccl_{algorithm}": {"status": "missing", "reason": reason}
                    for algorithm in selected_algorithms
                },
            }
            base_case["new_best_events"] = [_event_row(event, None) for event in new_best]
            base_case["first_exceeds"] = {
                name: _first_exceed(base_case["new_best_events"], baseline)
                for name, baseline in base_case["baselines"].items()
            }
            case_reports.append(base_case)
            continue

        try:
            syccl_config = _load_json_object(config_path)
            coll = syccl_config["coll"]
            coll_byte = _positive_float(coll.get("byte")) if isinstance(coll, dict) else None
            if coll_byte is None:
                raise ValueError("SyCCL config coll.byte must be positive")
        except (OSError, json.JSONDecodeError, KeyError, ValueError) as exc:
            base_case["baselines"] = {
                "syccl": {"status": "failed", "reason": str(exc)},
                **{
                    f"nccl_{algorithm}": {"status": "failed", "reason": str(exc)}
                    for algorithm in selected_algorithms
                },
            }
            base_case["new_best_events"] = [_event_row(event, None) for event in new_best]
            base_case["first_exceeds"] = {
                name: _first_exceed(base_case["new_best_events"], baseline)
                for name, baseline in base_case["baselines"].items()
            }
            case_reports.append(base_case)
            continue

        base_case["coll_byte"] = coll_byte
        search_config = bundle / "cases" / case_id / "config.json"
        base_case["config_differences"] = _config_differences(search_config, syccl_config)
        case_artifacts = artifact_root / "cases" / case_id

        if syccl_result is None or not syccl_result.is_file():
            syccl_baseline = {"status": "missing", "reason": "SyCCL result is missing"}
        else:
            syccl_baseline = _simulate_syccl(
                config=config_path,
                result=syccl_result,
                flow_sim_bin=flow_sim_bin,
                output_dir=case_artifacts / "syccl",
                coll_byte=coll_byte,
                cwd=bundle,
                timeout=timeout,
                force=force,
                runner=runner,
            )
        syccl_baseline["source"] = "syccl"
        baselines = {"syccl": syccl_baseline}

        collective = str(coll.get("name", ""))
        for algorithm in selected_algorithms:
            name = f"nccl_{algorithm}"
            if collective != "allgather":
                baseline = {
                    "status": "unsupported",
                    "reason": f"NCCL {algorithm} compact baseline only supports allgather",
                }
            else:
                try:
                    sketch = generate_baseline_sketch(syccl_config, algorithm)
                    sketch_path = case_artifacts / name / "candidate-sketch.json"
                    sketch_path.parent.mkdir(parents=True, exist_ok=True)
                    sketch_path.write_text(json.dumps(sketch, indent=2) + "\n", encoding="utf-8")
                    baseline = _simulate_sketch(
                        kind=name,
                        config=config_path,
                        sketch=sketch_path,
                        flow_sim_bin=flow_sim_bin,
                        output_dir=case_artifacts / name,
                        coll_byte=coll_byte,
                        cwd=bundle,
                        timeout=timeout,
                        force=force,
                        runner=runner,
                    )
                    baseline["sketch"] = str(sketch_path)
                except (KeyError, TypeError, ValueError, OSError) as exc:
                    baseline = {"status": "failed", "reason": str(exc)}
            baseline["source"] = name
            baselines[name] = baseline
        base_case["baselines"] = baselines

        artifacts = (
            discover_eval_artifacts(
                attempt_dir,
                tz=(log_started_at.tzinfo if log_started_at else timezone.utc),
            )
            if attempt_dir is not None
            else []
        )
        matched = match_new_best_artifacts(new_best, artifacts)
        event_rows: list[dict] = []
        for index, (event, artifact) in enumerate(zip(new_best, matched), start=1):
            row = _event_row(event, artifact)
            if artifact is None:
                row.update(
                    {
                        "canonical_status": "artifact_missing",
                        "reason": "could not map the logged score to an evaluator artifact",
                    }
                )
            else:
                result = _simulate_sketch(
                    kind="llm-new-best",
                    config=config_path,
                    sketch=artifact.sketch,
                    flow_sim_bin=flow_sim_bin,
                    output_dir=case_artifacts / "new-best" / f"{index:03d}",
                    coll_byte=coll_byte,
                    cwd=bundle,
                    timeout=timeout,
                    force=force,
                    runner=runner,
                )
                if result.get("status") == "succeeded":
                    row.update(
                        {
                            "canonical_status": "succeeded",
                            "canonical_time_us": result["time_us"],
                            "canonical_score": result["score"],
                            "canonical_output": result["output"],
                        }
                    )
                else:
                    row.update(
                        {
                            "canonical_status": "failed",
                            "reason": result.get("reason", "FlowSim failed"),
                        }
                    )
            event_rows.append(row)
        base_case["new_best_events"] = event_rows

        first_exceeds = {
            name: _first_exceed(event_rows, baseline)
            for name, baseline in baselines.items()
        }
        nccl_succeeded = [
            (name, baseline)
            for name, baseline in baselines.items()
            if name.startswith("nccl_") and baseline.get("status") == "succeeded"
        ]
        if nccl_succeeded:
            nccl_name, strongest_nccl = max(
                nccl_succeeded,
                key=lambda item: float(item[1]["score"]),
            )
            strongest_nccl_copy = dict(strongest_nccl)
            strongest_nccl_copy["source"] = nccl_name
            base_case["strongest_nccl_baseline"] = strongest_nccl_copy
            first_exceeds["best_nccl"] = _first_exceed(event_rows, strongest_nccl_copy)
        succeeded = [
            (name, baseline)
            for name, baseline in baselines.items()
            if baseline.get("status") == "succeeded"
        ]
        if succeeded:
            strongest_name, strongest = max(succeeded, key=lambda item: float(item[1]["score"]))
            strongest_copy = dict(strongest)
            strongest_copy["source"] = strongest_name
            base_case["strongest_baseline"] = strongest_copy
            first_exceeds["best_available"] = _first_exceed(event_rows, strongest_copy)
        base_case["first_exceeds"] = first_exceeds
        case_reports.append(base_case)

    summary = {
        "total_cases": len(case_reports),
        "cases_with_new_best": sum(bool(case["new_best_events"]) for case in case_reports),
        "syccl_baseline_succeeded": sum(
            case["baselines"].get("syccl", {}).get("status") == "succeeded"
            for case in case_reports
        ),
        "beat_syccl": sum(
            case["first_exceeds"].get("syccl", {}).get("status") == "exceeded"
            for case in case_reports
        ),
        "beat_best_nccl": sum(
            case["first_exceeds"].get("best_nccl", {}).get("status") == "exceeded"
            for case in case_reports
        ),
        "beat_best_available": sum(
            case["first_exceeds"].get("best_available", {}).get("status") == "exceeded"
            for case in case_reports
        ),
    }
    report = {
        "schema_version": 1,
        "generated_at": _now(),
        "bundle": str(bundle),
        "flow_sim_bin": str(flow_sim_bin),
        "score_definition": "syccl_config.coll.byte / flow_sim_time_us",
        "comparison": "strictly greater score (equivalently, strictly lower time_us)",
        "time_origin": "first timestamped line in the selected search.log",
        "attempt_time_origin": "attempt.started_at; includes case-worker queue delay",
        "summary": summary,
        "cases": case_reports,
    }
    return _write_reports(bundle, report, report_dir)
