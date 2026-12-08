from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

from .manifest import ManifestStore


def _read_time(path: Path) -> float | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    value = payload.get("time_us") if isinstance(payload, dict) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if value > 0 and math.isfinite(value) else None


def _read_score(path: Path) -> float | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    validity = payload.get("validity")
    if isinstance(validity, bool):
        return None
    if isinstance(validity, (int, float)) and (not math.isfinite(float(validity)) or validity <= 0):
        return None
    value = payload.get("combined_score", payload.get("score"))
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if value > 0 and math.isfinite(value) else None


def _read_coll_byte(path: Path) -> float | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    coll = payload.get("coll") if isinstance(payload, dict) else None
    value = coll.get("byte") if isinstance(coll, dict) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if value > 0 and math.isfinite(value) else None


def _resolve_output(eval_dir: Path, raw: object) -> Path | None:
    if not isinstance(raw, str) or not raw:
        return None
    path = Path(raw)
    return path if path.is_absolute() else eval_dir / path


def _resolve_sketch(eval_dir: Path, item: dict) -> tuple[str, Path] | None:
    name = item.get("name")
    if isinstance(name, str) and name:
        sketch = eval_dir / "flow-sim-inputs" / name / "candidate-sketch.json"
        return (name, sketch) if sketch.is_file() else None
    inputs = eval_dir / "flow-sim-inputs"
    sketches = sorted(inputs.glob("*/candidate-sketch.json")) if inputs.is_dir() else []
    if len(sketches) != 1:
        return None
    return sketches[0].parent.name, sketches[0]


def _best_candidate(attempt_dir: Path) -> dict | None:
    root = attempt_dir / "eval_artifacts" / "scheme1_direct_events"
    best: dict | None = None
    for manifest_path in sorted(root.glob("*/flow-sim-manifest.json")):
        eval_dir = manifest_path.parent
        config = eval_dir / "candidate-config.json"
        if not config.is_file():
            continue
        metrics_path = eval_dir / "metrics.json"
        has_metrics = metrics_path.is_file()
        metric_score = _read_score(metrics_path)
        if has_metrics and metric_score is None:
            continue
        coll_byte = _read_coll_byte(config)
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        cases = manifest.get("cases") if isinstance(manifest, dict) else None
        if not isinstance(cases, list):
            continue
        for item in cases:
            if not isinstance(item, dict):
                continue
            output = _resolve_output(eval_dir, item.get("rust_output"))
            sketch_info = _resolve_sketch(eval_dir, item)
            if output is None or sketch_info is None or not output.is_file():
                continue
            time_us = _read_time(output)
            if time_us is None:
                continue
            score = metric_score
            if score is None and coll_byte is not None:
                score = coll_byte / time_us
            if score is None:
                score = 1.0 / time_us
            name, sketch = sketch_info
            candidate = {
                "candidate": name,
                "time_us": time_us,
                "score": score,
                "config": config,
                "sketch": sketch,
                "flow_sim": output,
                "eval_dir": eval_dir,
            }
            if best is None or score > best["score"]:
                best = candidate
    return best


def _candidate_attempts(case_dir: Path, search: dict) -> list[tuple[str, Path, bool]]:
    if search["status"] == "succeeded":
        attempt_id = search.get("latest_successful_attempt")
        if isinstance(attempt_id, str):
            return [(attempt_id, case_dir / "search" / attempt_id, False)]
        return []

    if search["status"] != "failed":
        return []

    attempts: list[tuple[str, Path, bool]] = []
    for attempt in reversed(search.get("attempts", [])):
        attempt_id = attempt.get("id")
        raw_path = attempt.get("path")
        if not isinstance(attempt_id, str) or not isinstance(raw_path, str):
            continue
        attempt_path = Path(raw_path)
        if not attempt_path.is_absolute():
            attempt_path = case_dir.parent.parent / attempt_path
        attempts.append((attempt_id, attempt_path, True))
    return attempts


def select_all(bundle: Path) -> dict:
    bundle = bundle.resolve()
    store = ManifestStore(bundle / "manifest.json")
    manifest = store.load()

    for case_id, case in manifest["cases"].items():
        search = case["search"]
        selection = case["selection"]
        case_dir = bundle / "cases" / case_id
        attempt_candidates = _candidate_attempts(case_dir, search)
        if not attempt_candidates:
            if search["status"] == "succeeded":
                selection.clear()
                selection.update({"status": "failed", "reason": "successful search has no attempt"})
                continue
            if search["status"] == "failed":
                selection.clear()
                selection.update({"status": "skipped", "reason": "search failed"})
            continue

        best = None
        best_attempt_id = None
        recovered = False
        for attempt_id, attempt_path, attempt_recovered in attempt_candidates:
            candidate = _best_candidate(attempt_path)
            if candidate is None:
                continue
            if best is None or candidate["score"] > best["score"]:
                best = candidate
                best_attempt_id = attempt_id
                recovered = attempt_recovered

        if best is None:
            selection.clear()
            if search["status"] == "succeeded":
                selection.update({"status": "failed", "reason": "successful search has no valid candidate"})
            else:
                selection.update({"status": "failed", "reason": "failed search has no valid candidate"})
            continue

        best_dir = case_dir / "best"
        if best_dir.exists():
            shutil.rmtree(best_dir)
        best_dir.mkdir()
        shutil.copy2(best["config"], best_dir / "candidate-config.json")
        shutil.copy2(best["sketch"], best_dir / "candidate-sketch.json")
        shutil.copy2(best["flow_sim"], best_dir / "flow-sim.json")
        selection.clear()
        selection.update(
            {
                "status": "succeeded",
                "attempt_id": best_attempt_id,
                "candidate": best["candidate"],
                "time_us": best["time_us"],
                "score": best["score"],
                "source_eval_dir": str(best["eval_dir"].relative_to(bundle)),
                **({"recovered_from_failed_search": True} if recovered else {}),
            }
        )
        case["resim"] = {"status": "pending"}

    store.save(manifest)
    return manifest
