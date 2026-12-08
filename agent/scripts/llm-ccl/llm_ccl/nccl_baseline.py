from __future__ import annotations

import csv
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from .manifest import ManifestStore


BASELINE_ALGORITHMS = ("ring", "tree")
AGENT_ROOT = Path(__file__).resolve().parents[3]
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
Runner = Callable[..., int]


@dataclass(frozen=True)
class BaselineTopology:
    host_count: int
    gpus_per_host: int
    layer_groups: dict[int, dict[int, set[int]]]

    @property
    def gpu_count(self) -> int:
        return self.host_count * self.gpus_per_host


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


def _run(runner: Runner, command: list[str], *, cwd: Path, log_path: Path, timeout: float | None) -> int:
    try:
        return runner(command, cwd=cwd, log_path=log_path, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        log_path.write_text(f"command timed out: {exc}\n", encoding="utf-8")
        return 124
    except Exception as exc:
        log_path.write_text(f"command failed before completion: {exc}\n", encoding="utf-8")
        return 1


def _host_range(host: int, gpus_per_host: int) -> set[int]:
    begin = host * gpus_per_host
    return set(range(begin, begin + gpus_per_host))


def _derive_multirail_groups(
    host_count: int,
    gpus_per_host: int,
    nics_per_host: int,
    switch_count: int,
) -> dict[int, set[int]]:
    if gpus_per_host % nics_per_host:
        raise ValueError("host_gpu_num must be divisible by host_nic_num for multirail groups")
    if nics_per_host % switch_count:
        raise ValueError("host_nic_num must be divisible by multirail switch_num")
    gpus_per_nic = gpus_per_host // nics_per_host
    nics_per_switch = nics_per_host // switch_count
    groups: dict[int, set[int]] = {}
    for switch in range(switch_count):
        members: set[int] = set()
        nic_begin = switch * nics_per_switch
        nic_end = (switch + 1) * nics_per_switch
        for host in range(host_count):
            host_base = host * gpus_per_host
            for nic in range(nic_begin, nic_end):
                local_begin = nic * gpus_per_nic
                local_end = local_begin + gpus_per_nic
                members.update(range(host_base + local_begin, host_base + local_end))
        groups[switch] = members
    return groups


def _derive_first_pod_switch_groups(
    host_count: int,
    gpus_per_host: int,
    switch_count: int,
) -> dict[int, set[int]]:
    if host_count % switch_count:
        raise ValueError("host_num must be divisible by pod switch_num")
    hosts_per_switch = host_count // switch_count
    groups: dict[int, set[int]] = {}
    for switch in range(switch_count):
        members: set[int] = set()
        for host in range(switch * hosts_per_switch, (switch + 1) * hosts_per_switch):
            members.update(_host_range(host, gpus_per_host))
        groups[switch] = members
    return groups


def _derive_upper_pod_switch_groups(
    lower_groups: dict[int, set[int]],
    switch_count: int,
) -> dict[int, set[int]]:
    if len(lower_groups) % switch_count:
        raise ValueError("lower pod switch count must be divisible by upper switch_num")
    lower_per_switch = len(lower_groups) // switch_count
    ordered = sorted(lower_groups.items())
    groups: dict[int, set[int]] = {}
    for switch in range(switch_count):
        members: set[int] = set()
        for _, lower_members in ordered[switch * lower_per_switch : (switch + 1) * lower_per_switch]:
            members.update(lower_members)
        groups[switch] = members
    return groups


def _baseline_topology(config: dict) -> BaselineTopology:
    hosts = config["hosts"]
    host_count = int(hosts["host_num"])
    gpus_per_host = int(hosts["host_gpu_num"])
    nics_per_host = int(hosts["host_nic_num"])

    layer_groups: dict[int, dict[int, set[int]]] = {}
    previous_type = ""
    previous_layer_id: int | None = None
    for layer in config["topo"]:
        layer_id = int(layer["layer_id"])
        layer_type = layer["type"]
        if layer_type == "host":
            layer_groups[layer_id] = {
                host: _host_range(host, gpus_per_host) for host in range(host_count)
            }
        elif layer_type == "switch":
            switch_count = int(layer["switch_num"])
            switch_topo = layer.get("switch_topo")
            if previous_type == "nic" and switch_topo == "multirail":
                layer_groups[layer_id] = _derive_multirail_groups(
                    host_count,
                    gpus_per_host,
                    nics_per_host,
                    switch_count,
                )
            elif previous_type == "nic" and switch_topo == "pod":
                layer_groups[layer_id] = _derive_first_pod_switch_groups(
                    host_count,
                    gpus_per_host,
                    switch_count,
                )
            elif previous_type == "switch" and switch_topo == "pod" and previous_layer_id is not None:
                layer_groups[layer_id] = _derive_upper_pod_switch_groups(
                    layer_groups[previous_layer_id],
                    switch_count,
                )
        previous_type = layer_type
        previous_layer_id = layer_id

    if not layer_groups:
        raise ValueError("config has no usable layer groups")
    return BaselineTopology(host_count=host_count, gpus_per_host=gpus_per_host, layer_groups=layer_groups)


def _shortest_layer_group(topology: BaselineTopology, src: int, dst: int) -> tuple[int, int]:
    for layer in sorted(topology.layer_groups):
        for group, members in sorted(topology.layer_groups[layer].items()):
            if src in members and dst in members:
                return layer, group
    raise ValueError(f"no layer group connects GPU {src} -> GPU {dst}")


def generate_ring_sketch(config: dict) -> list[list]:
    topology = _baseline_topology(config)
    orders = [
        list(range(topology.gpu_count)),
        [
            host * topology.gpus_per_host + local_gpu
            for local_gpu in range(topology.gpus_per_host)
            for host in (
                range(topology.host_count)
                if local_gpu % 2 == 0
                else range(topology.host_count - 1, -1, -1)
            )
        ],
    ]
    selected: list[tuple[int, int, int, int]] | None = None
    for order in orders:
        edges: list[tuple[int, int, int, int]] = []
        try:
            for src, dst in zip(order, order[1:]):
                layer, group = _shortest_layer_group(topology, src, dst)
                edges.append((src, dst, layer, group))
        except ValueError:
            continue
        selected = edges
        break
    if selected is None:
        raise ValueError("cannot construct a connected NCCL ring path for this topology")

    transmissions: list[list] = []
    for step, (src, dst, layer, group) in enumerate(selected):
        transmissions.append([step, layer, group, [src], [dst]])
    return transmissions


def generate_tree_sketch(config: dict) -> list[list]:
    topology = _baseline_topology(config)
    transmissions: list[list] = []
    offset = 1
    step = 0
    while offset < topology.gpu_count:
        for src in range(offset):
            dst = src + offset
            if dst >= topology.gpu_count:
                continue
            layer, group = _shortest_layer_group(topology, src, dst)
            transmissions.append([step, layer, group, [src], [dst]])
        offset *= 2
        step += 1
    return transmissions


def generate_baseline_sketch(config: dict, algorithm: str) -> list[list]:
    if algorithm == "ring":
        return generate_ring_sketch(config)
    if algorithm == "tree":
        return generate_tree_sketch(config)
    raise ValueError(f"unknown NCCL baseline algorithm {algorithm!r}")


def _load_time_us(path: Path) -> float:
    data = json.loads(path.read_text(encoding="utf-8"))
    return float(data["time_us"])


def _format_float(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.6f}".rstrip("0").rstrip(".")


def _normal_algorithms(algorithms: Iterable[str] | None) -> tuple[str, ...]:
    selected = tuple(algorithms or BASELINE_ALGORITHMS)
    unknown = sorted(set(selected) - set(BASELINE_ALGORITHMS))
    if unknown:
        raise ValueError(f"unknown NCCL baseline algorithms: {unknown}")
    if not selected:
        raise ValueError("at least one NCCL baseline algorithm is required")
    return selected


def _simulate_one(
    *,
    bundle: Path,
    case_id: str,
    algorithm: str,
    flow_sim_bin: Path,
    force: bool,
    timeout: float | None,
    runner: Runner,
) -> dict:
    case_dir = bundle / "cases" / case_id
    config_path = case_dir / "config.json"
    baseline_dir = case_dir / "nccl_baseline" / algorithm
    sketch_path = baseline_dir / "candidate-sketch.json"
    output_path = baseline_dir / "flow-sim.json"
    log_path = baseline_dir / "flow-sim.log"
    baseline_dir.mkdir(parents=True, exist_ok=True)

    if output_path.is_file() and not force:
        try:
            return {
                "case_id": case_id,
                "baseline": algorithm,
                "status": "succeeded",
                "time_us": _load_time_us(output_path),
                "sketch_path": str(sketch_path.relative_to(bundle)) if sketch_path.is_file() else "",
                "output_path": str(output_path.relative_to(bundle)),
                "reason": "",
            }
        except Exception:
            pass

    config = json.loads(config_path.read_text(encoding="utf-8"))
    sketch = generate_baseline_sketch(config, algorithm)
    sketch_path.write_text(json.dumps(sketch, indent=2) + "\n", encoding="utf-8")

    command = [
        str(flow_sim_bin),
        "simulate-sketch",
        "--config",
        str(config_path),
        "--sketch",
        str(sketch_path),
        "--output",
        str(output_path),
    ]
    status = _run(runner, command, cwd=AGENT_ROOT, log_path=log_path, timeout=timeout)
    if status != 0 or not output_path.is_file():
        return {
            "case_id": case_id,
            "baseline": algorithm,
            "status": "failed",
            "time_us": None,
            "sketch_path": str(sketch_path.relative_to(bundle)),
            "output_path": str(output_path.relative_to(bundle)) if output_path.is_file() else "",
            "reason": f"flow-sim exit code {status}",
        }

    try:
        time_us = _load_time_us(output_path)
    except Exception as exc:
        return {
            "case_id": case_id,
            "baseline": algorithm,
            "status": "failed",
            "time_us": None,
            "sketch_path": str(sketch_path.relative_to(bundle)),
            "output_path": str(output_path.relative_to(bundle)),
            "reason": f"invalid flow-sim output: {exc}",
        }
    return {
        "case_id": case_id,
        "baseline": algorithm,
        "status": "succeeded",
        "time_us": time_us,
        "sketch_path": str(sketch_path.relative_to(bundle)),
        "output_path": str(output_path.relative_to(bundle)),
        "reason": "",
    }


def write_nccl_baseline_report(
    bundle: Path,
    *,
    flow_sim_bin: Path = DEFAULT_FLOW_SIM_BIN,
    algorithms: Iterable[str] | None = None,
    jobs: int = 1,
    force: bool = False,
    timeout: float | None = None,
    runner: Runner = _subprocess_runner,
) -> tuple[Path, Path]:
    bundle = bundle.expanduser().resolve()
    flow_sim_bin = flow_sim_bin.expanduser().resolve()
    selected_algorithms = _normal_algorithms(algorithms)
    max_workers = max(1, jobs)
    manifest = ManifestStore(bundle / "manifest.json").load()

    tasks = []
    case_items = sorted(manifest["cases"].items())
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for case_id, case in case_items:
            if case["collective"] != "allgather":
                continue
            if case["selection"]["status"] != "succeeded":
                continue
            for algorithm in selected_algorithms:
                tasks.append(
                    executor.submit(
                        _simulate_one,
                        bundle=bundle,
                        case_id=case_id,
                        algorithm=algorithm,
                        flow_sim_bin=flow_sim_bin,
                        force=force,
                        timeout=timeout,
                        runner=runner,
                    )
                )

        result_by_key: dict[tuple[str, str], dict] = {}
        for future in as_completed(tasks):
            result = future.result()
            result_by_key[(result["case_id"], result["baseline"])] = result

    rows: list[dict[str, str]] = []
    for case_id, case in case_items:
        if case["collective"] != "allgather":
            continue
        coll_byte = float(case["coll_byte"])
        llm_ccl_time = (
            float(case["selection"]["time_us"])
            if case["selection"]["status"] == "succeeded" and "time_us" in case["selection"]
            else None
        )
        llm_ccl_score = (
            coll_byte / llm_ccl_time
            if llm_ccl_time is not None and llm_ccl_time > 0
            else None
        )
        for algorithm in selected_algorithms:
            result = result_by_key.get((case_id, algorithm))
            baseline_time = result.get("time_us") if result else None
            baseline_score = (
                coll_byte / float(baseline_time)
                if baseline_time is not None and float(baseline_time) > 0
                else None
            )
            speedup = (
                float(baseline_time) / llm_ccl_time
                if baseline_time is not None and llm_ccl_time is not None and llm_ccl_time > 0
                else None
            )
            rows.append(
                {
                    "case_id": case_id,
                    "scale": str(case["scale"]),
                    "gpu_count": str(case["gpu_count"]),
                    "collective": str(case["collective"]),
                    "total_message_size": str(case["total_message_size"]),
                    "coll_byte": str(case["coll_byte"]),
                    "llm_ccl_time_us": _format_float(llm_ccl_time),
                    "llm_ccl_score": _format_float(llm_ccl_score),
                    "baseline": algorithm,
                    "baseline_status": result["status"] if result else "skipped",
                    "baseline_time_us": _format_float(float(baseline_time)) if baseline_time is not None else "",
                    "baseline_score": _format_float(baseline_score),
                    "llm_ccl_speedup_over_baseline": _format_float(speedup),
                    "baseline_sketch": result.get("sketch_path", "") if result else "",
                    "baseline_output": result.get("output_path", "") if result else "",
                    "reason": result.get("reason", "") if result else "selection not succeeded",
                }
            )

    report_dir = bundle / "reports"
    report_dir.mkdir(exist_ok=True)
    summary = {
        "total_cases": len(case_items),
        "reported_rows": len(rows),
        "baselines": list(selected_algorithms),
        "succeeded": sum(1 for row in rows if row["baseline_status"] == "succeeded"),
        "failed": sum(1 for row in rows if row["baseline_status"] == "failed"),
        "skipped": sum(1 for row in rows if row["baseline_status"] == "skipped"),
        "score_definition": "coll_byte / time_us",
        "speedup_definition": "baseline_time_us / llm_ccl_time_us",
    }
    json_path = report_dir / "nccl_baseline_report.json"
    csv_path = report_dir / "nccl_baseline_report.csv"
    json_path.write_text(
        json.dumps({"summary": summary, "cases": rows}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    fieldnames = [
        "case_id",
        "scale",
        "gpu_count",
        "collective",
        "total_message_size",
        "coll_byte",
        "llm_ccl_time_us",
        "llm_ccl_score",
        "baseline",
        "baseline_status",
        "baseline_time_us",
        "baseline_score",
        "llm_ccl_speedup_over_baseline",
        "baseline_sketch",
        "baseline_output",
        "reason",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return json_path, csv_path
