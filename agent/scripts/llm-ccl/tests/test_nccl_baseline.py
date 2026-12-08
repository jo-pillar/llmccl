from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_ROOT))

from llm_ccl.nccl_baseline import generate_ring_sketch, generate_tree_sketch, write_nccl_baseline_report


def _config() -> dict:
    return {
        "coll": {"name": "allgather", "byte": 1024},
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
    }


def _multirail_config() -> dict:
    return {
        "coll": {"name": "allgather", "byte": 1024},
        "hosts": {
            "host_num": 3,
            "host_gpu_num": 2,
            "host_nic_num": 2,
            "host_links": "nvswitch",
        },
        "topo": [
            {"layer_id": 0, "type": "local", "link_spec": "memcpy"},
            {"layer_id": 1, "type": "host", "link_spec": "nvlink"},
            {"layer_id": 2, "type": "nic", "link_spec": "link_nic"},
            {
                "layer_id": 3,
                "type": "switch",
                "switch_topo": "multirail",
                "switch_num": 2,
                "link_spec": "netlink",
            },
        ],
    }


class NcclBaselineTest(unittest.TestCase):
    def test_ring_uses_shortest_layer_groups_and_covers_each_gpu_once(self):
        sketch = generate_ring_sketch(_config())

        self.assertEqual(7, len(sketch))
        self.assertEqual([0, 1, 0, [0], [1]], sketch[0])
        self.assertEqual([1, 3, 0, [1], [2]], sketch[1])
        self.assertEqual([3, 4, 0, [3], [4]], sketch[3])
        self.assertEqual(list(range(1, 8)), [tx[4][0] for tx in sketch])

    def test_tree_uses_binomial_steps(self):
        sketch = generate_tree_sketch(_config())

        self.assertEqual(7, len(sketch))
        self.assertEqual([0, 1, 0, [0], [1]], sketch[0])
        self.assertEqual([1, 3, 0, [0], [2]], sketch[1])
        self.assertEqual([2, 4, 0, [0], [4]], sketch[3])
        self.assertEqual([1, 3, 4], sorted({tx[1] for tx in sketch}))
        self.assertEqual(list(range(1, 8)), sorted(tx[4][0] for tx in sketch))

    def test_ring_falls_back_to_serpentine_rails_when_global_order_is_disconnected(self):
        sketch = generate_ring_sketch(_multirail_config())

        self.assertEqual(5, len(sketch))
        self.assertEqual(
            [(0, 2), (2, 4), (4, 5), (5, 3), (3, 1)],
            [(tx[3][0], tx[4][0]) for tx in sketch],
        )
        self.assertEqual([3, 3, 1, 3, 3], [tx[1] for tx in sketch])

    def test_report_computes_speedup_from_fake_flow_sim_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "bundle"
            case_id = "4hosts-8gpu-allgather-8192B"
            case_dir = bundle / "cases" / case_id
            case_dir.mkdir(parents=True)
            (case_dir / "config.json").write_text(json.dumps(_config()), encoding="utf-8")
            manifest = {
                "schema_version": 1,
                "project": "unit",
                "launch_id": "unit",
                "cases": {
                    case_id: {
                        "scale": "4hosts-8gpu",
                        "gpu_count": 8,
                        "collective": "allgather",
                        "total_message_size": 8192,
                        "coll_byte": 1024,
                        "selection": {"status": "succeeded", "time_us": 10.0},
                        "search": {"status": "succeeded"},
                        "resim": {"status": "pending"},
                    }
                },
            }
            (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            times = {"ring": 100.0, "tree": 40.0}

            def runner(command, *, cwd, log_path, timeout):
                output = Path(command[command.index("--output") + 1])
                algorithm = output.parent.name
                output.write_text(json.dumps({"time_us": times[algorithm]}), encoding="utf-8")
                log_path.write_text("ok\n", encoding="utf-8")
                return 0

            _, csv_path = write_nccl_baseline_report(
                bundle,
                flow_sim_bin=Path("/tmp/flow-sim-rs"),
                runner=runner,
            )

            with csv_path.open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            by_algorithm = {row["baseline"]: row for row in rows}
            self.assertEqual("100", by_algorithm["ring"]["baseline_time_us"])
            self.assertEqual("10.24", by_algorithm["ring"]["baseline_score"])
            self.assertEqual("102.4", by_algorithm["ring"]["llm_ccl_score"])
            self.assertEqual("10", by_algorithm["ring"]["llm_ccl_speedup_over_baseline"])
            self.assertEqual("40", by_algorithm["tree"]["baseline_time_us"])
            self.assertEqual("25.6", by_algorithm["tree"]["baseline_score"])
            self.assertEqual("4", by_algorithm["tree"]["llm_ccl_speedup_over_baseline"])


if __name__ == "__main__":
    unittest.main()
