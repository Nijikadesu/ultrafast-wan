"""Offline NCCL controller gates; never import Torch or launch GPU workers."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("check_nccl", ROOT / "tools/check_nccl.py")
nccl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nccl)


class NCCLControllerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="ultrafast-wan-nccl-test-")
        self.addCleanup(temporary.cleanup)
        self.workspace = Path(temporary.name).resolve()
        self.project = self.workspace / "project"
        self.project.mkdir()
        root_patch = patch.object(nccl, "ROOT", self.project)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        self.python = self.workspace / "tools/conda-envs/ultrafast-wan/bin/python"
        self.python.parent.mkdir(parents=True)
        self.python.write_text("# Fake project interpreter; never executed.\n")
        settings = {"WORKSPACE_ROOT": str(self.workspace), "TOOLS_ROOT": str(self.workspace / "tools"),
                    "UF_ENV_PREFIX": str(self.python.parent.parent), "UF_PYTHON": str(self.python)}
        environment = patch.dict(os.environ, settings, clear=True)
        environment.start()
        self.addCleanup(environment.stop)
        self.rows = [{"physical_index": index,
                      "uuid": "GPU-{:08x}-aaaa-bbbb-cccc-{:012x}".format(index + 1, index + 1),
                      "name": "NVIDIA H100 80GB HBM3", "memory_total_mib": 81559,
                      "pci_bus_id": "00000000:{:02x}:00.0".format(index + 1)} for index in range(4)]

    def invoke(self, *arguments):
        output, errors = io.StringIO(), io.StringIO()
        with redirect_stdout(output), redirect_stderr(errors):
            result = nccl.main(list(arguments))
        return result, output.getvalue(), errors.getvalue()

    def option(self, command, *names):
        for name in names:
            for index, token in enumerate(command):
                if token.startswith(name + "="):
                    return token.split("=", 1)[1]
                if token == name and index + 1 < len(command):
                    return command[index + 1]
        self.fail("Missing launch option: " + "/".join(names))

    def test_default_dry_run_does_not_probe_import_torch_or_write(self):
        run_dir = self.project / "runs" / "nccl-plan"
        before = set(self.project.rglob("*"))
        torch_modules = {name for name in sys.modules if name == "torch" or name.startswith("torch.")}
        with patch.dict(os.environ, {"UF_EXECUTE": "1"}), patch.object(nccl, "query_inventory") as query, \
                patch.object(nccl, "launch_job") as launch, patch.object(nccl.subprocess, "run") as run, \
                patch.object(nccl.subprocess, "Popen") as popen:
            code, _, error = self.invoke("--run-dir", str(run_dir))
        self.assertEqual(code, 0, error)
        query.assert_not_called()
        launch.assert_not_called()
        run.assert_not_called()
        popen.assert_not_called()
        self.assertEqual(set(self.project.rglob("*")), before)
        self.assertEqual({name for name in sys.modules if name == "torch" or name.startswith("torch.")}, torch_modules)

    def test_csv_inventory_is_typed_and_preserves_physical_identifiers(self):
        csv = "\n".join("{physical_index}, {uuid}, {name}, {memory_total_mib}, {pci_bus_id}".format(**row)
                        for row in self.rows) + "\n"
        parsed = nccl.parse_inventory(csv)
        self.assertEqual(parsed, self.rows)
        self.assertIsInstance(parsed[0]["physical_index"], int)
        self.assertIsInstance(parsed[0]["memory_total_mib"], int)

    def test_visibility_integer_and_uuid_order_define_local_rank(self):
        devices = nccl.select_devices(self.rows)
        self.assertEqual([row["local_rank"] for row in devices], [0, 1, 2, 3])
        nccl.validate_inventory(devices)
        selected = nccl.select_devices(self.rows, visible="3,1,0,2")
        self.assertEqual([row["physical_index"] for row in selected], [3, 1, 0, 2])
        self.assertEqual([row["local_rank"] for row in selected], [0, 1, 2, 3])
        prefix = self.rows[2]["uuid"][:12]
        selected = nccl.select_devices(self.rows, visible=prefix + "," + self.rows[0]["uuid"])
        self.assertEqual([row["physical_index"] for row in selected], [2, 0])
        for visible in ("", "-1"):
            with self.subTest(visible=visible):
                self.assertEqual(nccl.select_devices(self.rows, visible=visible), [])

    def test_visibility_rejects_duplicates_invalid_ambiguous_and_mig(self):
        invalid = ("0,0", "0," + self.rows[0]["uuid"], "4", "invalid", "0,,1",
                   "GPU-0000000", "MIG-GPU-00000001/1/0", "0,-1")
        for visible in invalid:
            with self.subTest(visible=visible), self.assertRaises(nccl.NCCLError):
                nccl.select_devices(self.rows, visible=visible)

    def test_inventory_requires_four_unique_full_capacity_h100s(self):
        devices = nccl.select_devices(self.rows)
        nccl.validate_inventory(devices)
        cases = []
        cases.append(devices[:1])
        cases.append(devices[:3])
        duplicate = deepcopy(devices)
        duplicate[-1]["uuid"] = duplicate[0]["uuid"]
        cases.append(duplicate)
        wrong_model = deepcopy(devices)
        wrong_model[0]["name"] = "NVIDIA A100 80GB PCIe"
        cases.append(wrong_model)
        too_small = deepcopy(devices)
        too_small[0]["memory_total_mib"] = 75 * 1024 - 1
        cases.append(too_small)
        mig = deepcopy(devices)
        mig[0]["uuid"] = "MIG-GPU-00000001/1/0"
        cases.append(mig)
        for index, case_devices in enumerate(cases):
            with self.subTest(case=index), self.assertRaises(nccl.NCCLError):
                nccl.validate_inventory(case_devices)
        boundary = deepcopy(devices)
        boundary[0]["memory_total_mib"] = 75 * 1024
        nccl.validate_inventory(boundary)

    def test_single_gpu_execute_fails_and_records_failure_without_launch(self):
        run_dir = self.project / "runs" / "single-gpu-rejected"
        with patch.object(nccl, "query_inventory", return_value=self.rows[:1]), \
                patch.object(nccl, "launch_job") as launch, patch.object(nccl.subprocess, "run") as run, \
                patch.object(nccl.subprocess, "Popen") as popen:
            code, _, _ = self.invoke("--execute", "--run-dir", str(run_dir))
        self.assertEqual(code, 2)
        launch.assert_not_called()
        run.assert_not_called()
        popen.assert_not_called()
        reports = [json.loads(path.read_text()) for path in run_dir.rglob("*.json")]
        self.assertTrue(any(report.get("status") == "failed" for report in reports), reports)
        self.assertTrue(list(run_dir.rglob("*.log")))
        self.assertNotIn("torch", sys.modules)

    def test_outside_existing_and_symlink_escaping_run_dirs_are_rejected(self):
        runs = self.project / "runs"
        runs.mkdir()
        existing = runs / "existing"
        existing.mkdir()
        sentinel = existing / "keep.txt"
        sentinel.write_text("keep")
        outside = self.workspace / "outside"
        outside.mkdir()
        link = runs / "escape"
        link.symlink_to(outside, target_is_directory=True)
        for run_dir in (outside / "new-run", existing, link / "new-run", runs):
            with self.subTest(run_dir=run_dir), patch.object(nccl, "query_inventory") as query, \
                    patch.object(nccl, "launch_job") as launch, patch.object(nccl.subprocess, "run") as run:
                code, _, _ = self.invoke("--run-dir", str(run_dir))
                self.assertNotEqual(code, 0)
                query.assert_not_called()
                launch.assert_not_called()
                run.assert_not_called()
        self.assertEqual(sentinel.read_text(), "keep")
        self.assertEqual(list(outside.iterdir()), [])

    def test_launch_command_uses_four_ranks_zero_restarts_and_declared_timeout(self):
        run_dir = self.project / "runs" / "command-only"
        script = self.project / "tools" / "check_nccl.py"
        command = nccl.build_launch_command(str(self.python), run_dir, 43, script_path=script)
        self.assertEqual(command[:3], [str(self.python), "-m", "torch.distributed.run"])
        self.assertIn("--standalone", command)
        self.assertEqual(self.option(command, "--nnodes"), "1")
        self.assertEqual(self.option(command, "--nproc_per_node", "--nproc-per-node"), "4")
        self.assertEqual(self.option(command, "--max_restarts", "--max-restarts"), "0")
        self.assertEqual(self.option(command, "--timeout-seconds"), "43")
        self.assertIn(str(script), command)
        self.assertIn("--worker", command)
        self.assertIn("--execute", command)
        self.assertFalse(run_dir.exists())


    def test_rank_receipts_require_complete_bindings_collectives_versions_and_cleanup(self):
        devices = nccl.select_devices(self.rows)
        valid = [{"rank": index, "local_rank": index, "world_size": 4, "backend": "nccl",
                  "device_uuid": device["uuid"], "status": "passed", "passed": True,
                  "all_reduce_passed": True, "all_gather_passed": True,
                  "broadcast_passed": True, "barrier_passed": True,
                  "all_reduce_results": [{"elements": count, "passed": True, "max_abs_error": 0.0}
                                         for count in nccl.ALL_REDUCE_SIZES],
                  "total_memory_bytes": device["memory_total_mib"] * 1024 * 1024,
                  "process_group_destroyed": True,
                  "runtime_versions": {"python": "3.12.16", "torch": "2.12.0+cu126",
                                       "torch_cuda": "12.6", "nccl": [2, 27, 3]}}
                 for index, device in enumerate(devices)]
        nccl.validate_rank_reports(valid, devices)
        cases = []
        cases.append(("missing-rank-report", deepcopy(valid[:-1])))
        for name in ("duplicate-rank", "missing-rank-identity", "wrong-uuid", "numeric-error",
                     "missing-versions", "missing-nccl-version", "versions-differ", "not-destroyed"):
            ranks = deepcopy(valid)
            if name == "duplicate-rank":
                ranks[-1]["rank"] = 0
            elif name == "missing-rank-identity":
                del ranks[0]["rank"]
            elif name == "wrong-uuid":
                ranks[0]["device_uuid"] = self.rows[1]["uuid"]
            elif name == "numeric-error":
                ranks[0]["all_reduce_results"][0]["max_abs_error"] = 0.01
            elif name == "missing-versions":
                del ranks[0]["runtime_versions"]
            elif name == "missing-nccl-version":
                del ranks[0]["runtime_versions"]["nccl"]
            elif name == "versions-differ":
                ranks[1]["runtime_versions"]["torch"] = "2.12.1"
            elif name == "not-destroyed":
                ranks[0]["process_group_destroyed"] = False
            cases.append((name, ranks))
        for field in ("passed", "all_reduce_passed", "all_gather_passed", "broadcast_passed", "barrier_passed"):
            ranks = deepcopy(valid)
            ranks[0][field] = False
            cases.append((field + "-false", ranks))
        for name, ranks in cases:
            with self.subTest(case=name), self.assertRaises(nccl.NCCLError):
                nccl.validate_rank_reports(ranks, devices)

    def test_launcher_timeout_cleans_process_group_and_retains_log(self):
        run_dir = self.project / "runs" / "mock-timeout"
        run_dir.mkdir(parents=True)
        command = ["never-executed"]
        with patch.object(nccl.subprocess, "Popen") as popen, patch.object(nccl, "_stop_group") as stop:
            process = popen.return_value
            process.wait.side_effect = nccl.subprocess.TimeoutExpired(command, 1)
            with self.assertRaises(nccl.NCCLError):
                nccl.launch_job(command, run_dir, {}, 1)
            popen.assert_called_once()
            stop.assert_called_once_with(process)
        self.assertTrue(run_dir.is_dir())
        logs = list(run_dir.glob("*.log"))
        self.assertTrue(logs)
        self.assertTrue(all(path.is_file() for path in logs))


if __name__ == "__main__":
    unittest.main()
