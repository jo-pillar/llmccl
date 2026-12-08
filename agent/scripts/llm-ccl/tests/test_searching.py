from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import psutil


SCRIPT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_ROOT))

from llm_ccl.preparation import prepare_bundle
from llm_ccl.project_loader import discover_projects
from llm_ccl.searching import _subprocess_runner, search_all


class SearchingTest(unittest.TestCase):
    def _bundle(self, root: Path) -> tuple[Path, str]:
        project = discover_projects()["v100_dgx2_clos"]
        case_id = project.cases[0].case_id
        return prepare_bundle(project, root, "unit", {case_id}), case_id

    def test_successful_case_uses_only_llm_elite_all_and_is_not_rerun(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle, case_id = self._bundle(Path(tmp))
            commands: list[list[str]] = []

            def succeed(command, *, env, cwd, log_path, timeout):
                commands.append(command)
                self.assertEqual(str(bundle / "cases" / case_id / "config.json"), env["SYCCL_BASE_CONFIG"])
                self.assertEqual(
                    str(bundle / "cases" / case_id / "search" / "attempt-0001" / "eval_artifacts"),
                    env["SYCCL_EVAL_ARTIFACT_DIR"],
                )
                return 0

            search_all(bundle, model="test-model", runner=succeed)
            search_all(bundle, model="test-model", runner=succeed)

            self.assertEqual(1, len(commands))
            command = commands[0]
            self.assertEqual("llm_elite", command[command.index("--selector") + 1])
            self.assertEqual("all", command[command.index("--elite-selection-strategy") + 1])
            self.assertNotIn("--llm-elite-auto-accept", command)
            self.assertNotIn("--disable-profile-data", command)
            manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
            search = manifest["cases"][case_id]["search"]
            self.assertEqual("succeeded", search["status"])
            self.assertEqual("attempt-0001", search["latest_successful_attempt"])
            self.assertEqual(1, len(search["attempts"]))

    def test_failed_case_gets_a_new_attempt_on_the_next_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle, case_id = self._bundle(Path(tmp))
            exit_codes = iter((17, 0))

            def run(command, *, env, cwd, log_path, timeout):
                return next(exit_codes)

            search_all(bundle, model="test-model", runner=run)
            search_all(bundle, model="test-model", runner=run)

            manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
            search = manifest["cases"][case_id]["search"]
            self.assertEqual(["failed", "succeeded"], [item["status"] for item in search["attempts"]])
            self.assertEqual(["attempt-0001", "attempt-0002"], [item["id"] for item in search["attempts"]])
            self.assertEqual("attempt-0002", search["latest_successful_attempt"])

    def test_failed_case_is_not_rerun_when_retry_failed_is_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle, case_id = self._bundle(Path(tmp))
            commands: list[list[str]] = []

            def fail(command, *, env, cwd, log_path, timeout):
                commands.append(command)
                return 17

            search_all(bundle, model="test-model", runner=fail)
            search_all(bundle, model="test-model", retry_failed=False, runner=fail)

            manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
            search = manifest["cases"][case_id]["search"]
            self.assertEqual(["failed"], [item["status"] for item in search["attempts"]])
            self.assertEqual(["attempt-0001"], [item["id"] for item in search["attempts"]])
            self.assertEqual(1, len(commands))

    def test_ablation_switches_are_forwarded_to_simpletes_and_evaluator(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle, _case_id = self._bundle(Path(tmp))
            commands: list[list[str]] = []
            envs: list[dict[str, str]] = []

            def succeed(command, *, env, cwd, log_path, timeout):
                commands.append(command)
                envs.append(env)
                return 0

            search_all(
                bundle,
                model="test-model",
                max_generations=12,
                k_candidates=3,
                llm_policy_pool_size=13,
                disable_reflection=True,
                disable_failure_patterns=True,
                disable_profile_data=True,
                llm_elite_auto_accept=True,
                restart_every_n=4,
                runner=succeed,
            )

            command = commands[0]
            self.assertIn("--disable-reflection", command)
            self.assertIn("--disable-failure-patterns", command)
            self.assertIn("--disable-profile-data", command)
            self.assertIn("--llm-elite-auto-accept", command)
            self.assertEqual("13", command[command.index("--llm-policy-pool-size") + 1])
            self.assertEqual("4", command[command.index("--restart-every-n") + 1])
            self.assertEqual("1", envs[0]["SYCCL_EVALUATOR_SCORE_ONLY"])
            instruction_path = Path(command[command.index("--instruction") + 1])
            self.assertEqual("instruction.no-profile.txt", instruction_path.name)
            instruction = instruction_path.read_text(encoding="utf-8")
            self.assertIn("`combined_score`", instruction)
            self.assertNotIn("`bottleneck_profile`", instruction)
            self.assertNotIn("## Bottleneck Profile", instruction)

    def test_extra_env_is_passed_without_command_line_api_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle, _case_id = self._bundle(Path(tmp))
            commands: list[list[str]] = []
            envs: list[dict[str, str]] = []

            def succeed(command, *, env, cwd, log_path, timeout):
                commands.append(command)
                envs.append(env)
                return 0

            search_all(
                bundle,
                model="openai/test-model",
                extra_args=["--api-base", "https://example.invalid/v1"],
                extra_env={"OPENAI_API_KEY": "secret-key"},
                runner=succeed,
            )

            self.assertEqual("secret-key", envs[0]["OPENAI_API_KEY"])
            self.assertNotIn("secret-key", commands[0])
            self.assertNotIn("--api-key", commands[0])

    def test_timeout_log_does_not_include_command_or_api_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def time_out(command, *, env, cwd, log_path, timeout):
                raise subprocess.TimeoutExpired(command, timeout=timeout)

            exit_code = search_all(
                self._bundle(root)[0],
                model="openai/test-model",
                extra_args=["--api-key", "secret-key"],
                runner=time_out,
            )["cases"]

            self.assertTrue(exit_code)
            log_path = next(root.glob("*/unit/cases/*/search/attempt-0001/search.log"))
            log_text = log_path.read_text(encoding="utf-8")
            self.assertIn("search timed out after", log_text)
            self.assertNotIn("secret-key", log_text)

    def test_timeout_kills_descendants_that_started_new_sessions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            child_pid_path = root / "child.pid"
            child_code = "import time; time.sleep(60)"
            parent_code = (
                "import subprocess, sys, time\n"
                f"child = subprocess.Popen([sys.executable, '-c', {child_code!r}], start_new_session=True)\n"
                f"open({str(child_pid_path)!r}, 'w').write(str(child.pid))\n"
                "time.sleep(60)\n"
            )

            with self.assertRaises(subprocess.TimeoutExpired):
                _subprocess_runner(
                    [sys.executable, "-c", parent_code],
                    env=os.environ.copy(),
                    cwd=root,
                    log_path=root / "search.log",
                    timeout=1,
                )

            self.assertTrue(child_pid_path.is_file())
            child_pid = int(child_pid_path.read_text(encoding="utf-8"))
            try:
                child = psutil.Process(child_pid)
                running = child.is_running() and child.status() != psutil.STATUS_ZOMBIE
            except psutil.NoSuchProcess:
                running = False
            finally:
                if "child" in locals() and running:
                    child.kill()
            self.assertFalse(running, f"timed-out descendant {child_pid} is still running")

    def test_timeout_sends_sigterm_before_hard_kill(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            term_path = root / "terminated.txt"
            program = (
                "import signal, sys, time\n"
                f"term_path = {str(term_path)!r}\n"
                "def handle(sig, frame):\n"
                "    open(term_path, 'w').write('terminated')\n"
                "    sys.exit(0)\n"
                "signal.signal(signal.SIGTERM, handle)\n"
                "time.sleep(60)\n"
            )

            with self.assertRaises(subprocess.TimeoutExpired):
                _subprocess_runner(
                    [sys.executable, "-c", program],
                    env=os.environ.copy(),
                    cwd=root,
                    log_path=root / "search.log",
                    timeout=1,
                )

            self.assertEqual("terminated", term_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
