from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


SCRIPT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_ROOT))

import run as llm_ccl_run
from llm_ccl.project_loader import discover_projects


class CliTest(unittest.TestCase):
    def test_prepare_command_creates_a_bundle(self):
        case_id = discover_projects()["v100_dgx2_clos"].cases[0].case_id
        with tempfile.TemporaryDirectory() as tmp:
            completed = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_ROOT / "run.py"),
                    "prepare",
                    "v100_dgx2_clos",
                    "--bundle-root",
                    tmp,
                    "--launch-id",
                    "unit",
                    "--case",
                    case_id,
                ],
                cwd=SCRIPT_ROOT.parents[1],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )

            self.assertEqual(0, completed.returncode, completed.stderr)
            self.assertTrue((Path(tmp) / "v100_dgx2_clos" / "unit" / "manifest.json").is_file())

    def test_syccl_config_template_arg_is_available_on_solve_entrypoints(self):
        parser = llm_ccl_run._parser()

        solve_args = parser.parse_args(
            [
                "syccl-solve",
                "/tmp/bundle",
                "--syccl-config-template",
                "/tmp/solve-template.json",
            ]
        )
        run_args = parser.parse_args(
            [
                "run",
                "v100_dgx2_clos",
                "--model",
                "test-model",
                "--syccl-config-template",
                "/tmp/solve-template.json",
            ]
        )

        self.assertEqual(Path("/tmp/solve-template.json"), solve_args.syccl_config_template)
        self.assertEqual(Path("/tmp/solve-template.json"), run_args.syccl_config_template)

    def test_nccl_baseline_command_accepts_algorithm_and_jobs(self):
        parser = llm_ccl_run._parser()

        args = parser.parse_args(
            [
                "nccl-baseline",
                "/tmp/bundle",
                "--algorithm",
                "ring",
                "--jobs",
                "4",
                "--baseline-timeout",
                "30",
                "--force",
            ]
        )

        self.assertEqual(Path("/tmp/bundle"), args.bundle)
        self.assertEqual(["ring"], args.algorithms)
        self.assertEqual(4, args.jobs)
        self.assertEqual(30.0, args.baseline_timeout)
        self.assertTrue(args.force)

    def test_time_to_beat_command_accepts_external_case_metadata(self):
        parser = llm_ccl_run._parser()

        args = parser.parse_args(
            [
                "time-to-beat",
                "/tmp/bundle",
                "--case-metadata-csv",
                "/tmp/configs.csv",
                "--case-metadata-csv",
                "/tmp/results.csv",
                "--algorithm",
                "tree",
                "--case",
                "case-a",
                "--flow-sim-timeout",
                "45",
                "--force",
            ]
        )

        self.assertEqual(Path("/tmp/bundle"), args.bundle)
        self.assertEqual(
            [Path("/tmp/configs.csv"), Path("/tmp/results.csv")],
            args.case_metadata_csv,
        )
        self.assertEqual(["tree"], args.algorithms)
        self.assertEqual(["case-a"], args.cases)
        self.assertEqual(45.0, args.flow_sim_timeout)
        self.assertTrue(args.force)

    def test_full_history_ablation_expands_pool_and_disables_restart(self):
        args = argparse.Namespace(
            model="test-model",
            jobs=1,
            max_generations=12,
            k_candidates=3,
            eval_concurrency=8,
            gen_concurrency=4,
            llm_policy_pool_size=4,
            flow_sim_bin=Path("/tmp/flow-sim-rs"),
            search_timeout=None,
            api_base=None,
            api_key=None,
            max_tokens=None,
            disable_reflection=False,
            disable_failure_patterns=False,
            disable_profile_data=False,
            llm_elite_auto_accept=False,
            restart_every_n=None,
            ablation_full_history=True,
            ablation_score_only_feedback=False,
        )

        with patch.object(llm_ccl_run, "search_all") as search_all:
            llm_ccl_run._search(Path("/tmp/bundle"), args)

        kwargs = search_all.call_args.kwargs
        self.assertEqual(13, kwargs["llm_policy_pool_size"])
        self.assertEqual(5, kwargs["restart_every_n"])
        self.assertTrue(kwargs["llm_elite_auto_accept"])

    def test_score_only_ablation_disables_all_feedback_channels(self):
        args = argparse.Namespace(
            model="test-model",
            jobs=1,
            max_generations=12,
            k_candidates=3,
            eval_concurrency=8,
            gen_concurrency=4,
            llm_policy_pool_size=100,
            flow_sim_bin=Path("/tmp/flow-sim-rs"),
            search_timeout=None,
            api_base=None,
            api_key=None,
            max_tokens=None,
            disable_reflection=False,
            disable_failure_patterns=False,
            disable_profile_data=False,
            llm_elite_auto_accept=False,
            restart_every_n=None,
            ablation_full_history=False,
            ablation_score_only_feedback=True,
        )

        with patch.object(llm_ccl_run, "search_all") as search_all:
            llm_ccl_run._search(Path("/tmp/bundle"), args)

        kwargs = search_all.call_args.kwargs
        self.assertTrue(kwargs["disable_reflection"])
        self.assertTrue(kwargs["disable_failure_patterns"])
        self.assertTrue(kwargs["disable_profile_data"])


if __name__ == "__main__":
    unittest.main()
