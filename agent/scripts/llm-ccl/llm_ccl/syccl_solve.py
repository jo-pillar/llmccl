from __future__ import annotations

import copy
import json
import math
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .manifest import ManifestStore


DEFAULT_SYCCL_BIN = Path(__file__).resolve().parents[4] / "syccl" / "build" / "synthesize"
CASE_CONFIG_KEYS = ("coll", "hosts", "topo", "host_links", "link_spec", "topodsl_params")

Runner = Callable[..., int]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sort_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return 2**63 - 1
    return value


def _solve_case_order(item: tuple[str, dict]) -> tuple[int, int, int, str, str]:
    case_id, case = item
    return (
        _sort_int(case.get("gpu_count")),
        _sort_int(case.get("total_message_size")),
        _sort_int(case.get("coll_byte")),
        str(case.get("collective", "")),
        case_id,
    )


def _subprocess_runner(command, *, env, cwd, log_path, timeout) -> int:
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(
            command,
            cwd=cwd,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
    return completed.returncode


def _run_one(
    runner: Runner,
    command: list[str],
    env: dict[str, str],
    cwd: Path,
    log_path: Path,
    timeout: float | None,
) -> int:
    try:
        return runner(command, env=env, cwd=cwd, log_path=log_path, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        log_path.write_text(f"SyCCL solve timed out: {exc}\n", encoding="utf-8")
        return 124
    except Exception as exc:
        log_path.write_text(f"SyCCL solve failed before completion: {exc}\n", encoding="utf-8")
        return 1


def _load_json_object(path: Path, label: str) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"{label} must be a JSON object")
    return config


def _case_config_from_template(source_config: dict, template_config: dict | None) -> dict:
    if template_config is None:
        return copy.deepcopy(source_config)
    config = copy.deepcopy(template_config)
    for key in CASE_CONFIG_KEYS:
        if key in source_config:
            config[key] = copy.deepcopy(source_config[key])
    return config


def _load_solve_config(
    source: Path,
    output: Path,
    sketch_path: Path,
    template_config: dict | None = None,
) -> dict:
    source_config = _load_json_object(source, "config")
    config = _case_config_from_template(source_config, template_config)
    solver = config.get("solver")
    if not isinstance(solver, dict) or not isinstance(solver.get("mip_config"), dict):
        raise ValueError("config is missing solver.mip_config; prepare a new bundle with a solve-capable template")
    if not isinstance(config.get("prune"), dict):
        raise ValueError("config is missing prune settings")
    algo_solve = config.get("algo_solve")
    if not isinstance(algo_solve, dict):
        raise ValueError("config is missing algo_solve settings")
    algo_solve["solve_output"] = str(output)
    sketch = config.setdefault("sketch", {})
    if not isinstance(sketch, dict):
        raise ValueError("config sketch settings must be a JSON object")
    sketch["sketch_path"] = str(sketch_path)
    return config


def _same_config_template(state: dict, config_template: Path | None) -> bool:
    expected = str(config_template) if config_template is not None else None
    actual = state.get("config_template")
    if expected is None:
        return actual is None
    return actual == expected


def _mark_existing_result(
    state: dict,
    *,
    bundle: Path,
    output_path: Path,
    config_path: Path,
) -> None:
    previous_config_template = state.get("config_template")
    state.clear()
    state.update(
        {
            "status": "succeeded",
            "output": str(output_path.relative_to(bundle)),
            "finished_at": _now(),
        }
    )
    if config_path.is_file():
        state["config"] = str(config_path.relative_to(bundle))
    if isinstance(previous_config_template, str):
        state["config_template"] = previous_config_template
    best_time = _best_time_us(output_path)
    if best_time is not None:
        state["time_us"] = best_time


def _best_time_us(output: Path) -> float | None:
    try:
        payload = json.loads(output.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    values = payload.get("alg_times") if isinstance(payload, dict) else None
    if not isinstance(values, list):
        return None
    valid = [
        float(value)
        for value in values
        if not isinstance(value, bool)
        and isinstance(value, (int, float))
        and float(value) > 0
        and math.isfinite(float(value))
    ]
    return min(valid) if valid else None


def solve_all(
    bundle: Path,
    *,
    synthesize_bin: Path = DEFAULT_SYCCL_BIN,
    config_template: Path | None = None,
    jobs: int = 1,
    timeout: float | None = None,
    parallel_threads: int | None = None,
    runner: Runner = _subprocess_runner,
) -> dict:
    if jobs <= 0:
        raise ValueError("jobs must be positive")
    if parallel_threads is not None and parallel_threads <= 0:
        raise ValueError("parallel_threads must be positive")

    bundle = bundle.expanduser().resolve()
    synthesize_bin = synthesize_bin.expanduser().resolve()
    config_template = config_template.expanduser().resolve() if config_template is not None else None
    template_config = (
        _load_json_object(config_template, "config template")
        if config_template is not None
        else None
    )
    if runner is _subprocess_runner:
        if not synthesize_bin.is_file():
            raise FileNotFoundError(f"SyCCL synthesize binary not found: {synthesize_bin}")
        if not os.access(synthesize_bin, os.X_OK):
            raise PermissionError(f"SyCCL synthesize binary is not executable: {synthesize_bin}")
    store = ManifestStore(bundle / "manifest.json")
    manifest = store.load()
    scheduled: list[tuple[str, list[str], dict[str, str], Path, Path, Path]] = []

    for case_id, case in sorted(manifest["cases"].items(), key=_solve_case_order):
        state = case.setdefault("syccl_solve", {"status": "pending"})
        existing_output = state.get("output")
        if (
            state.get("status") == "succeeded"
            and isinstance(existing_output, str)
            and (bundle / existing_output).is_file()
            and _same_config_template(state, config_template)
        ):
            continue

        case_dir = bundle / "cases" / case_id
        solve_dir = case_dir / "syccl-solve"
        solve_dir.mkdir(exist_ok=True)
        config_path = solve_dir / "config.json"
        output_path = solve_dir / "result.json"
        log_path = solve_dir / "solve.log"
        if output_path.is_file():
            _mark_existing_result(
                state,
                bundle=bundle,
                output_path=output_path,
                config_path=config_path,
            )
            continue

        try:
            config = _load_solve_config(
                case_dir / "config.json",
                output_path.resolve(),
                (solve_dir / "sketch.json").resolve(),
                template_config,
            )
            config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            state.clear()
            state.update({"status": "failed", "reason": str(exc), "finished_at": _now()})
            if config_template is not None:
                state["config_template"] = str(config_template)
            continue

        state.clear()
        state.update(
            {
                "status": "running",
                "config": str(config_path.relative_to(bundle)),
                "started_at": _now(),
            }
        )
        if config_template is not None:
            state["config_template"] = str(config_template)
        env = os.environ.copy()
        if parallel_threads is not None:
            env["SYNTHESIZE_PARALLEL_THREAD_NUM"] = str(parallel_threads)
        command = [str(synthesize_bin), "-f", str(config_path), "solve"]
        scheduled.append((case_id, command, env, synthesize_bin.parent, log_path, output_path))

    store.save(manifest)
    if not scheduled:
        return manifest

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {
            pool.submit(_run_one, runner, command, env, cwd, log_path, timeout): (
                case_id,
                output_path,
            )
            for case_id, command, env, cwd, log_path, output_path in scheduled
        }
        for future in as_completed(futures):
            case_id, output_path = futures[future]
            exit_code = future.result()

            def finish(payload: dict) -> None:
                state = payload["cases"][case_id]["syccl_solve"]
                state["exit_code"] = exit_code
                state["finished_at"] = _now()
                if exit_code == 0 and output_path.is_file():
                    state["status"] = "succeeded"
                    state["output"] = str(output_path.relative_to(bundle))
                    best_time = _best_time_us(output_path)
                    if best_time is not None:
                        state["time_us"] = best_time
                else:
                    state["status"] = "failed"
                    state["reason"] = (
                        "SyCCL exited successfully but did not create solve_output"
                        if exit_code == 0
                        else f"SyCCL exited with status {exit_code}"
                    )

            manifest = store.update(finish)

    return manifest
