from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_ROOT))

from llm_ccl.preparation import prepare_bundle
from llm_ccl.project_loader import discover_projects
from llm_ccl.syccl_solve import solve_all


class SycclSolveTest(unittest.TestCase):
    def _bundle(self, root: Path) -> tuple[Path, str]:
        project = discover_projects()["v100_dgx2_clos"]
        case_id = project.cases[0].case_id
        return prepare_bundle(project, root, "unit", {case_id}), case_id

    def test_solves_the_same_case_config_and_is_resumable(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle, case_id = self._bundle(Path(tmp))
            original_path = bundle / "cases" / case_id / "config.json"
            original = json.loads(original_path.read_text(encoding="utf-8"))
            calls: list[list[str]] = []

            def succeed(command, *, env, cwd, log_path, timeout):
                calls.append(command)
                self.assertEqual("3", env["SYNTHESIZE_PARALLEL_THREAD_NUM"])
                self.assertEqual(Path("/tmp"), cwd)
                config_path = Path(command[command.index("-f") + 1])
                solve_config = json.loads(config_path.read_text(encoding="utf-8"))
                self.assertEqual(original["coll"], solve_config["coll"])
                self.assertEqual(original["hosts"], solve_config["hosts"])
                self.assertEqual(original["topo"], solve_config["topo"])
                self.assertEqual(original["link_spec"], solve_config["link_spec"])
                output = Path(solve_config["algo_solve"]["solve_output"])
                output.write_text('{"alg_times": [12.5, 7.25]}\n', encoding="utf-8")
                return 0

            solve_all(
                bundle,
                synthesize_bin=Path("/tmp/synthesize"),
                parallel_threads=3,
                runner=succeed,
            )
            solve_all(
                bundle,
                synthesize_bin=Path("/tmp/synthesize"),
                parallel_threads=3,
                runner=succeed,
            )

            self.assertEqual(1, len(calls))
            self.assertEqual("solve", calls[0][-1])
            manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
            state = manifest["cases"][case_id]["syccl_solve"]
            self.assertEqual("succeeded", state["status"])
            self.assertEqual(7.25, state["time_us"])
            self.assertTrue((bundle / state["output"]).is_file())

    def test_rejects_old_incomplete_configs_without_starting_syccl(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle, case_id = self._bundle(Path(tmp))
            config_path = bundle / "cases" / case_id / "config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config.pop("solver")
            config_path.write_text(json.dumps(config), encoding="utf-8")
            calls: list[list[str]] = []

            def runner(command, *, env, cwd, log_path, timeout):
                calls.append(command)
                return 0

            solve_all(bundle, synthesize_bin=Path("/tmp/synthesize"), runner=runner)

            self.assertEqual([], calls)
            manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
            state = manifest["cases"][case_id]["syccl_solve"]
            self.assertEqual("failed", state["status"])
            self.assertIn("solver.mip_config", state["reason"])

    def test_skips_case_when_result_json_already_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle, case_id = self._bundle(Path(tmp))
            case_dir = bundle / "cases" / case_id
            solve_dir = case_dir / "syccl-solve"
            solve_dir.mkdir()
            existing_solve_config = {"already": "solved"}
            solve_config_path = solve_dir / "config.json"
            solve_config_path.write_text(json.dumps(existing_solve_config) + "\n", encoding="utf-8")
            (solve_dir / "result.json").write_text('{"alg_times": [9.0, 4.5]}\n', encoding="utf-8")
            config_path = case_dir / "config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config.pop("solver")
            config_path.write_text(json.dumps(config), encoding="utf-8")
            template_path = Path(tmp) / "new-template.json"
            template_path.write_text('{"solver": {"mip_config": {}}}\n', encoding="utf-8")
            manifest_path = bundle / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["cases"][case_id]["syccl_solve"] = {
                "status": "running",
                "config_template": "/tmp/old-template.json",
            }
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            calls: list[list[str]] = []

            def runner(command, *, env, cwd, log_path, timeout):
                calls.append(command)
                return 0

            solve_all(
                bundle,
                synthesize_bin=Path("/tmp/synthesize"),
                config_template=template_path,
                runner=runner,
            )

            self.assertEqual([], calls)
            self.assertEqual(existing_solve_config, json.loads(solve_config_path.read_text(encoding="utf-8")))
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            state = manifest["cases"][case_id]["syccl_solve"]
            self.assertEqual("succeeded", state["status"])
            self.assertEqual("cases/" + case_id + "/syccl-solve/result.json", state["output"])
            self.assertEqual("/tmp/old-template.json", state["config_template"])
            self.assertEqual(4.5, state["time_us"])

    def test_can_solve_with_custom_config_template(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle, case_id = self._bundle(Path(tmp))
            original_path = bundle / "cases" / case_id / "config.json"
            original = json.loads(original_path.read_text(encoding="utf-8"))
            template = json.loads(original_path.read_text(encoding="utf-8"))
            template["coll"] = {"name": "broadcast", "byte": 1}
            template["hosts"] = {"host_num": 999, "host_gpu_num": 1, "host_nic_num": 1}
            template["link_spec"]["nvlink"] = {"bw_mbpus": 999.0, "lat_us": 999.0}
            template["solver"]["mip_config"]["time_limit_h"] = 11
            template["prune"]["limit_num_steps"] = 7
            template["algo_solve"]["filter_balance_ratio"] = 2.5
            template_path = Path(tmp) / "custom-syccl-template.json"
            template_path.write_text(json.dumps(template, indent=2) + "\n", encoding="utf-8")

            def succeed(command, *, env, cwd, log_path, timeout):
                config_path = Path(command[command.index("-f") + 1])
                solve_config = json.loads(config_path.read_text(encoding="utf-8"))
                self.assertEqual(original["coll"], solve_config["coll"])
                self.assertEqual(original["hosts"], solve_config["hosts"])
                self.assertEqual(original["topo"], solve_config["topo"])
                self.assertEqual(original["link_spec"], solve_config["link_spec"])
                self.assertEqual(11, solve_config["solver"]["mip_config"]["time_limit_h"])
                self.assertEqual(7, solve_config["prune"]["limit_num_steps"])
                self.assertEqual(2.5, solve_config["algo_solve"]["filter_balance_ratio"])
                output = Path(solve_config["algo_solve"]["solve_output"])
                output.write_text('{"alg_times": [3.0]}\n', encoding="utf-8")
                return 0

            solve_all(
                bundle,
                synthesize_bin=Path("/tmp/synthesize"),
                config_template=template_path,
                runner=succeed,
            )

            manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
            state = manifest["cases"][case_id]["syccl_solve"]
            self.assertEqual("succeeded", state["status"])
            self.assertEqual(str(template_path.resolve()), state["config_template"])

    def test_solves_cases_from_small_to_large(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = discover_projects()["v100_dgx2_clos"]
            selected = project.cases[:3]
            bundle = prepare_bundle(
                project,
                Path(tmp),
                "unit",
                {case.case_id for case in selected},
            )
            manifest_path = bundle / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["cases"] = {
                case.case_id: manifest["cases"][case.case_id]
                for case in reversed(selected)
            }
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            calls: list[str] = []

            def succeed(command, *, env, cwd, log_path, timeout):
                config_path = Path(command[command.index("-f") + 1])
                calls.append(config_path.parent.parent.name)
                solve_config = json.loads(config_path.read_text(encoding="utf-8"))
                Path(solve_config["algo_solve"]["solve_output"]).write_text(
                    '{"alg_times": [1.0]}\n',
                    encoding="utf-8",
                )
                return 0

            solve_all(bundle, synthesize_bin=Path("/tmp/synthesize"), jobs=1, runner=succeed)

            self.assertEqual([case.case_id for case in selected], calls)


if __name__ == "__main__":
    unittest.main()
