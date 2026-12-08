from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path


SCRIPT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_ROOT))

from llm_ccl.time_to_beat import analyze_time_to_beat, parse_new_best_log


def _config(*, bandwidth: float) -> dict:
    return {
        "coll": {"name": "allgather", "byte": 1000},
        "hosts": {
            "host_num": 4,
            "host_gpu_num": 2,
            "host_nic_num": 1,
            "host_links": "nvswitch",
        },
        "topo": [
            {"layer_id": 0, "type": "local", "link_spec": "memcpy"},
            {"layer_id": 1, "type": "host", "link_spec": "nvlink"},
            {"layer_id": 2, "type": "nic", "link_spec": "link_nic"},
            {
                "layer_id": 3,
                "type": "switch",
                "switch_topo": "pod",
                "switch_num": 2,
                "link_spec": "netlink_leaf",
            },
            {
                "layer_id": 4,
                "type": "switch",
                "switch_topo": "pod",
                "switch_num": 1,
                "link_spec": "netlink_spine",
            },
        ],
        "link_spec": {
            "memcpy": {"bw_mbpus": 10, "lat_us": 0.01},
            "nvlink": {"bw_mbpus": bandwidth, "lat_us": 3},
            "link_nic": {"bw_mbpus": bandwidth, "lat_us": 0},
            "netlink_leaf": {"bw_mbpus": bandwidth, "lat_us": 3},
            "netlink_spine": {"bw_mbpus": bandwidth, "lat_us": 1},
        },
    }


class TimeToBeatTest(unittest.TestCase):
    def test_log_elapsed_uses_actual_log_start_and_handles_midnight(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "search.log"
            log.write_text(
                "(23:59:50) Initial score: -10000000000.000000\n"
                "(00:00:05) New best score: 7.500000 at chain 0 "
                "(prev: -10000000000.000000, node: abcdef12 at chain 0)\n",
                encoding="utf-8",
            )

            started, events = parse_new_best_log(
                log,
                attempt_started_at=datetime(2026, 7, 23, 20, 0, tzinfo=timezone.utc),
            )

            self.assertEqual("2026-07-23T23:59:50+00:00", started.isoformat())
            self.assertEqual(1, len(events))
            self.assertEqual("2026-07-24T00:00:05+00:00", events[0].occurred_at.isoformat())
            self.assertEqual(15.0, events[0].search_elapsed_seconds)
            self.assertEqual(14405.0, events[0].attempt_elapsed_seconds)

    def test_resimulates_all_arms_with_syccl_config_and_finds_strict_first_exceed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle = root / "bundle"
            case_id = "4hosts-8gpu-allgather-8000B"
            case_dir = bundle / "cases" / case_id
            attempt_dir = case_dir / "search" / "attempt-0001"
            attempt_dir.mkdir(parents=True)
            search_config = case_dir / "config.json"
            syccl_config = case_dir / "syccl-solve" / "config.json"
            syccl_result = case_dir / "syccl-solve" / "result.json"
            syccl_config.parent.mkdir()
            search_config.write_text(json.dumps(_config(bandwidth=0.1)), encoding="utf-8")
            syccl_config.write_text(json.dumps(_config(bandwidth=0.2)), encoding="utf-8")
            syccl_result.write_text("{}", encoding="utf-8")
            (attempt_dir / "search.log").write_text(
                "(12:00:05) Initial score: -10000000000.000000\n"
                "(12:00:15) New best score: 4.000000 at chain 0 "
                "(prev: -10000000000.000000, node: aaaaaaaa at chain 0)\n"
                "(12:00:25) New best score: 12.000000 at chain 0 "
                "(prev: 4.000000, node: bbbbbbbb at chain 0)\n"
                "(12:00:35) New best score: 30.000000 at chain 0 "
                "(prev: 12.000000, node: cccccccc at chain 0)\n",
                encoding="utf-8",
            )
            eval_root = attempt_dir / "eval_artifacts" / "scheme1_direct_events"
            for stamp, score in (
                ("20260723-120014", 4.0),
                ("20260723-120024", 12.0),
                ("20260723-120034", 30.0),
            ):
                eval_dir = eval_root / f"eval_{stamp}_1_test"
                sketch = eval_dir / "flow-sim-inputs" / "candidate-000" / "candidate-sketch.json"
                sketch.parent.mkdir(parents=True)
                sketch.write_text("[]", encoding="utf-8")
                (eval_dir / "metrics.json").write_text(
                    json.dumps({"combined_score": score}),
                    encoding="utf-8",
                )

            manifest = {
                "schema_version": 1,
                "project": "unit",
                "launch_id": "unit",
                "cases": {
                    case_id: {
                        "gpu_count": 8,
                        "collective": "allgather",
                        "total_message_size": 8000,
                        "search": {
                            "status": "failed",
                            "attempts": [
                                {
                                    "id": "attempt-0001",
                                    "path": str(attempt_dir.relative_to(bundle)),
                                    "started_at": "2026-07-23T10:00:00+00:00",
                                    "status": "failed",
                                }
                            ],
                        },
                        "selection": {"status": "succeeded", "attempt_id": "attempt-0001"},
                        "syccl_solve": {
                            "status": "succeeded",
                            "config": str(syccl_config.relative_to(bundle)),
                            "output": str(syccl_result.relative_to(bundle)),
                        },
                    }
                },
            }
            (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            seen_configs: list[Path] = []

            def runner(command, *, cwd, log_path, timeout):
                config = Path(command[command.index("--config") + 1]).resolve()
                seen_configs.append(config)
                output = Path(command[command.index("--output") + 1])
                if command[1] == "simulate":
                    payload = {
                        "solutions": [
                            {"solution_index": 0, "rust_time_us": 100.0},
                            {"solution_index": 1, "rust_time_us": 125.0},
                        ]
                    }
                elif "nccl_ring" in output.parts:
                    payload = {"time_us": 200.0}
                elif "nccl_tree" in output.parts:
                    payload = {"time_us": 125.0}
                elif "001" in output.parts:
                    payload = {"time_us": 250.0}
                elif "002" in output.parts:
                    payload = {"time_us": 100.0}
                else:
                    payload = {"time_us": 40.0}
                output.write_text(json.dumps(payload), encoding="utf-8")
                log_path.write_text("ok\n", encoding="utf-8")
                return 0

            json_path, csv_path = analyze_time_to_beat(
                bundle,
                flow_sim_bin=root / "flow-sim-rs",
                runner=runner,
            )

            report = json.loads(json_path.read_text(encoding="utf-8"))
            case = report["cases"][0]
            self.assertEqual(["link_spec"], case["config_differences"])
            self.assertTrue(seen_configs)
            self.assertEqual({syccl_config.resolve()}, set(seen_configs))
            self.assertEqual(10.0, case["baselines"]["syccl"]["score"])
            self.assertEqual(5.0, case["baselines"]["nccl_ring"]["score"])
            self.assertEqual(8.0, case["baselines"]["nccl_tree"]["score"])

            self.assertEqual(20.0, case["first_exceeds"]["nccl_ring"]["search_elapsed_seconds"])
            self.assertEqual(20.0, case["first_exceeds"]["nccl_tree"]["search_elapsed_seconds"])
            self.assertEqual(20.0, case["first_exceeds"]["best_nccl"]["search_elapsed_seconds"])
            # The second canonical score ties SyCCL at 10.0; strict exceed is the third event.
            self.assertEqual(30.0, case["first_exceeds"]["syccl"]["search_elapsed_seconds"])
            self.assertEqual(30.0, case["first_exceeds"]["best_available"]["search_elapsed_seconds"])
            self.assertEqual(10.0, case["new_best_events"][1]["canonical_score"])

            with csv_path.open(encoding="utf-8") as handle:
                rows = {row["baseline"]: row for row in csv.DictReader(handle)}
            self.assertEqual("exceeded", rows["syccl"]["first_exceed_status"])
            self.assertEqual("exceeded", rows["best_nccl"]["first_exceed_status"])
            self.assertEqual("30.0", rows["best_available"]["first_exceed_search_seconds"])


if __name__ == "__main__":
    unittest.main()
