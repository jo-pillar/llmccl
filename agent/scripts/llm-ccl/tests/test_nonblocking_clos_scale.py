from __future__ import annotations

import sys
import unittest
from pathlib import Path


SCRIPT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_ROOT))

from llm_ccl.project_loader import discover_projects
from llm_ccl.topology import render_case_topology


class NonBlockingClosScaleTest(unittest.TestCase):
    def test_leaf_spine_bandwidth_matches_leaf_downlinks(self):
        project = discover_projects()["v100_dgx2_clos_scale"]
        expected_gbps = {
            "16hosts-256gpu": 100,
            "32hosts-512gpu": 200,
            "64hosts-1024gpu": 400,
            "128hosts-2048gpu": 400,
            "256hosts-4096gpu": 400,
            "512hosts-8192gpu": 400,
            "1024hosts-16384gpu": 400,
        }

        cases_by_scale = {}
        for case in project.cases:
            cases_by_scale.setdefault(case.scale.name, case)

        for scale, bandwidth_gbps in expected_gbps.items():
            with self.subTest(scale=scale):
                rendered = render_case_topology(cases_by_scale[scale], project.topology_template)
                params = rendered.topo.params
                hosts_per_leaf = params.hosts // params.leaf_switches
                expected_mbpus = params.net_bw_mbpus * hosts_per_leaf / params.spine_switches

                self.assertAlmostEqual(expected_mbpus, params.spine_bw_mbpus)
                self.assertAlmostEqual(bandwidth_gbps / 1000, params.spine_bw_mbpus)
                self.assertIn(f"LinkSpec('{bandwidth_gbps}GB/s', \"0.5us\")", rendered.source)

    def test_regular_v100_project_keeps_template_bandwidth(self):
        project = discover_projects()["v100_dgx2_clos"]

        rendered = render_case_topology(project.cases[0], project.topology_template)

        self.assertEqual(0.1, rendered.topo.params.spine_bw_mbpus)


if __name__ == "__main__":
    unittest.main()
