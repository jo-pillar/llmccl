from __future__ import annotations

import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

import psutil
from simpletes.utils.text import without_profile_documentation

from .manifest import ManifestStore


AGENT_ROOT = Path(__file__).resolve().parents[3]
EVALUATOR = AGENT_ROOT / "datasets" / "syccl" / "scheme1_direct_events" / "evaluator.py"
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
TIMEOUT_TERMINATE_GRACE_SECONDS = 30.0
FINAL_RESULTS_GRACE_SECONDS = 20.0
FINAL_RESULTS_POLL_SECONDS = 5.0

Runner = Callable[..., int]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_search_command(
    case_dir: Path,
    attempt_dir: Path,
    *,
    model: str,
    max_generations: int,
    k_candidates: int,
    eval_concurrency: int,
    gen_concurrency: int,
    llm_policy_pool_size: int,
    disable_reflection: bool,
    disable_failure_patterns: bool = False,
    disable_profile_data: bool = False,
    llm_elite_auto_accept: bool = False,
    restart_every_n: int | None = None,
    instruction_path: Path | None = None,
    extra_args: Sequence[str] = (),
) -> list[str]:
    return [
        "uv",
        "run",
        "python",
        "main.py",
        "--init-program",
        str(case_dir / "init_program.py"),
        "--evaluator",
        str(EVALUATOR),
        "--instruction",
        str(instruction_path or case_dir / "instruction.txt"),
        "--selector",
        "llm_elite",
        "--elite-selection-strategy",
        "all",
        "--num-chains",
        "1",
        "--k-candidates",
        str(k_candidates),
        "--stream-k-candidates",
        "--max-generations",
        str(max_generations),
        "--eval-concurrency",
        str(eval_concurrency),
        "--gen-concurrency",
        str(gen_concurrency),
        "--init-eval-repeats",
        "1",
        "--llm-policy-pool-size",
        str(llm_policy_pool_size),
        *(["--restart-every-n", str(restart_every_n)] if restart_every_n is not None else []),
        "--output-path",
        str(attempt_dir / "checkpoints"),
        "--model",
        model,
        "--save-llm-io",
        "--skip-preflight",
        *(["--disable-reflection"] if disable_reflection else []),
        *(["--disable-failure-patterns"] if disable_failure_patterns else []),
        *(["--disable-profile-data"] if disable_profile_data else []),
        *(["--llm-elite-auto-accept"] if llm_elite_auto_accept else []),
        *extra_args,
    ]


def _kill_process_tree(process: subprocess.Popen) -> None:
    """Force-stop the process and every descendant, including new sessions."""
    try:
        root = psutil.Process(process.pid)
    except psutil.NoSuchProcess:
        process.wait()
        return

    descendants: list[psutil.Process] = []
    seen = {root.pid}
    pending = [root]
    while pending:
        current = pending.pop()
        try:
            current.suspend()
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            continue
        except psutil.AccessDenied:
            pass

        try:
            children = current.children()
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            continue
        for child in children:
            if child.pid in seen:
                continue
            seen.add(child.pid)
            descendants.append(child)
            pending.append(child)

    for child in reversed(descendants):
        try:
            child.kill()
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            pass

    try:
        process.kill()
    except ProcessLookupError:
        pass
    process.wait()
    psutil.wait_procs(descendants, timeout=1)


def _terminate_process_tree(process: subprocess.Popen, *, grace_seconds: float) -> None:
    """Ask the root process to stop cleanly before hard-killing leftovers."""
    try:
        root = psutil.Process(process.pid)
        descendants = root.children(recursive=True)
    except psutil.NoSuchProcess:
        process.wait()
        return

    try:
        root.terminate()
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        pass
    except psutil.AccessDenied:
        _kill_process_tree(process)
        return

    try:
        process.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        _kill_process_tree(process)
        return

    alive = []
    for child in descendants:
        try:
            if child.is_running() and child.status() != psutil.STATUS_ZOMBIE:
                child.terminate()
                alive.append(child)
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            pass
    _, alive = psutil.wait_procs(alive, timeout=1)
    for child in alive:
        try:
            child.kill()
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            pass


def _subprocess_runner(command, *, env, cwd, log_path, timeout) -> int:
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"LLM_CCL_SEARCH_SUBPROCESS_STARTED_AT {_now()}\n")
        log.flush()
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        final_seen_at: float | None = None
        try:
            if timeout is None:
                while True:
                    try:
                        exit_code = process.wait(timeout=FINAL_RESULTS_POLL_SECONDS)
                        log.write(f"LLM_CCL_SEARCH_SUBPROCESS_FINISHED_AT {_now()} exit_code={exit_code}\n")
                        log.flush()
                        return exit_code
                    except subprocess.TimeoutExpired:
                        if final_seen_at is None:
                            try:
                                if "Final Results" in log_path.read_text(encoding="utf-8", errors="replace"):
                                    final_seen_at = datetime.now(timezone.utc).timestamp()
                            except OSError:
                                pass
                        elif datetime.now(timezone.utc).timestamp() - final_seen_at >= FINAL_RESULTS_GRACE_SECONDS:
                            _terminate_process_tree(process, grace_seconds=TIMEOUT_TERMINATE_GRACE_SECONDS)
                            log.write(f"LLM_CCL_SEARCH_SUBPROCESS_FINISHED_AT {_now()} exit_code=0\n")
                            log.flush()
                            return 0
            exit_code = process.wait(timeout=timeout)
            log.write(f"LLM_CCL_SEARCH_SUBPROCESS_FINISHED_AT {_now()} exit_code={exit_code}\n")
            log.flush()
            return exit_code
        except subprocess.TimeoutExpired:
            _terminate_process_tree(process, grace_seconds=TIMEOUT_TERMINATE_GRACE_SECONDS)
            log.write(f"LLM_CCL_SEARCH_SUBPROCESS_TIMED_OUT_AT {_now()} timeout_seconds={timeout}\n")
            log.flush()
            raise
        except BaseException:
            _kill_process_tree(process)
            raise


def _run_one(runner: Runner, command: list[str], env: dict[str, str], log_path: Path, timeout: float | None) -> int:
    try:
        return runner(command, env=env, cwd=AGENT_ROOT, log_path=log_path, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        with log_path.open("a", encoding="utf-8") as log:
            timeout_seconds = exc.timeout if exc.timeout is not None else timeout
            log.write(f"search timed out after {timeout_seconds} seconds\n")
        return 124
    except Exception as exc:
        log_path.write_text(f"search failed before completion: {exc}\n", encoding="utf-8")
        return 1


def search_all(
    bundle: Path,
    *,
    model: str,
    jobs: int = 1,
    max_generations: int = 10000,
    k_candidates: int = 4,
    eval_concurrency: int = 1,
    gen_concurrency: int = 1,
    llm_policy_pool_size: int = 100,
    flow_sim_bin: Path = DEFAULT_FLOW_SIM_BIN,
    timeout: float | None = None,
    disable_reflection: bool = False,
    disable_failure_patterns: bool = False,
    disable_profile_data: bool = False,
    llm_elite_auto_accept: bool = False,
    restart_every_n: int | None = None,
    extra_args: Sequence[str] = (),
    extra_env: dict[str, str] | None = None,
    retry_failed: bool = True,
    runner: Runner = _subprocess_runner,
) -> dict:
    if jobs <= 0:
        raise ValueError("jobs must be positive")
    bundle = bundle.resolve()
    store = ManifestStore(bundle / "manifest.json")
    manifest = store.load()
    scheduled: list[tuple[str, str, list[str], dict[str, str], Path]] = []

    for case_id, case in manifest["cases"].items():
        search = case["search"]
        if search["status"] == "succeeded":
            continue
        if search["status"] == "failed" and not retry_failed:
            continue
        for old_attempt in search["attempts"]:
            if old_attempt["status"] == "running":
                old_attempt["status"] = "failed"
                old_attempt["finished_at"] = _now()
                old_attempt["error"] = "interrupted before completion"

        attempt_id = f"attempt-{len(search['attempts']) + 1:04d}"
        case_dir = bundle / "cases" / case_id
        attempt_dir = case_dir / "search" / attempt_id
        (attempt_dir / "checkpoints").mkdir(parents=True)
        (attempt_dir / "eval_artifacts").mkdir()
        attempt = {
            "id": attempt_id,
            "status": "running",
            "path": str(attempt_dir.relative_to(bundle)),
            "started_at": _now(),
        }
        search["attempts"].append(attempt)
        search["status"] = "running"

        env = os.environ.copy()
        env["SYCCL_BASE_CONFIG"] = str(case_dir / "config.json")
        env["SYCCL_EVAL_ARTIFACT_DIR"] = str(attempt_dir / "eval_artifacts")
        env["FLOW_SIM_BIN"] = str(flow_sim_bin)
        if extra_env:
            env.update(extra_env)
        instruction_path = case_dir / "instruction.txt"
        if disable_profile_data:
            env["SYCCL_EVALUATOR_SCORE_ONLY"] = "1"
            no_profile_instruction = attempt_dir / "instruction.no-profile.txt"
            no_profile_instruction.write_text(
                without_profile_documentation(instruction_path.read_text(encoding="utf-8")),
                encoding="utf-8",
            )
            instruction_path = no_profile_instruction
        command = build_search_command(
            case_dir,
            attempt_dir,
            model=model,
            max_generations=max_generations,
            k_candidates=k_candidates,
            eval_concurrency=eval_concurrency,
            gen_concurrency=gen_concurrency,
            llm_policy_pool_size=llm_policy_pool_size,
            disable_reflection=disable_reflection,
            disable_failure_patterns=disable_failure_patterns,
            disable_profile_data=disable_profile_data,
            llm_elite_auto_accept=llm_elite_auto_accept,
            restart_every_n=restart_every_n,
            instruction_path=instruction_path,
            extra_args=extra_args,
        )
        scheduled.append((case_id, attempt_id, command, env, attempt_dir / "search.log"))

    if not scheduled:
        return manifest
    store.save(manifest)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {
            pool.submit(_run_one, runner, command, env, log_path, timeout): (case_id, attempt_id)
            for case_id, attempt_id, command, env, log_path in scheduled
        }
        for future in as_completed(futures):
            case_id, attempt_id = futures[future]
            exit_code = future.result()

            def finish(payload: dict) -> None:
                search = payload["cases"][case_id]["search"]
                attempt = next(item for item in search["attempts"] if item["id"] == attempt_id)
                attempt["status"] = "succeeded" if exit_code == 0 else "failed"
                attempt["exit_code"] = exit_code
                attempt["finished_at"] = _now()
                search["status"] = attempt["status"]
                if exit_code == 0:
                    search["latest_successful_attempt"] = attempt_id

            manifest = store.update(finish)

    return manifest
