"""Offline safety tests; no Conda, package installation, or GPUs required."""
from contextlib import redirect_stderr, redirect_stdout
import ast
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ultrafast_wan import environment as env


class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.project = self.root / "project"
        self.project.mkdir()
        self.workspace_env = {"WORKSPACE_ROOT": str(self.root), "TOOLS_ROOT": str(self.root / "tools")}

    def test_install_defaults_to_side_effect_free_plan(self):
        output = io.StringIO()
        with patch.dict("os.environ", {"HF_TOKEN": "must-never-appear", "UF_EXECUTE": "1"}, clear=True):
            with patch.object(env.subprocess, "run") as run, redirect_stdout(output):
                status = env.main(["install", "--project-root", str(self.project)])
        self.assertEqual(status, 0)
        run.assert_not_called()
        self.assertEqual(list(self.project.iterdir()), [])
        self.assertEqual(json.loads(output.getvalue())["mode"], "dry-run")
        self.assertNotIn("must-never-appear", output.getvalue())

    def test_preflight_defaults_to_no_gpu_or_subprocess(self):
        with patch.dict("os.environ", {}, clear=True), patch.object(env.subprocess, "run") as run:
            with redirect_stdout(io.StringIO()):
                self.assertEqual(env.main(["preflight", "--project-root", str(self.project)]), 0)
        run.assert_not_called()

    def test_cpu_preflight_without_execute_is_side_effect_free(self):
        output = io.StringIO()
        with patch.dict("os.environ", {}, clear=True), patch.object(env.subprocess, "run") as run:
            with redirect_stdout(output):
                self.assertEqual(env.main(["preflight", "--cpu", "--project-root", str(self.project)]), 0)
        report = json.loads(output.getvalue())
        self.assertEqual(report["mode"], "dry-run")
        self.assertEqual(report["scope"], "cpu-readiness-only")
        self.assertFalse(report["gpu_checked"])
        run.assert_not_called()
        self.assertEqual(list(self.project.iterdir()), [])

    def test_cpu_mode_refuses_static_and_install_before_any_operation(self):
        for arguments in (["preflight", "--cpu", "--static"], ["install", "--cpu"],
                          ["install", "--cpu", "--execute"]):
            with self.subTest(arguments=arguments), patch.object(env.subprocess, "run") as run:
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                    env.main(arguments + ["--project-root", str(self.project)])
                self.assertEqual(error.exception.code, 2)
                run.assert_not_called()
        self.assertEqual(list(self.project.iterdir()), [])

    def test_cpu_probe_has_no_gpu_calls_and_is_python38_syntax(self):
        ast.parse(env.CPU_PROBE, feature_version=(3, 8))
        for forbidden in ("cuda", "is_available", "nvidia-smi", "subprocess", "flash_attn", "fastvideo_kernel"):
            self.assertNotIn(forbidden, env.CPU_PROBE)
        self.assertIn('find_spec("fastvideo")', env.CPU_PROBE)

    def test_portable_wrapper_placeholder_remains_dry_run_only(self):
        placeholder = self.project / ".runtime" / "envs" / "ultrafast-wan"
        config = {"UF_ENV_PREFIX": str(placeholder), "UF_PYTHON": str(placeholder / "bin" / "python")}
        paths = env.configured_paths(self.project, config)
        self.assertIsNone(paths.prefix)
        args = type("Args", (), {"execute": True, "torch_backend": "cu126", "attention": "sdpa"})()
        with patch.dict("os.environ", {}, clear=True), patch.object(env.subprocess, "run") as run:
            with self.assertRaises(env.EnvironmentError):
                env.install(paths, args)
        run.assert_not_called()

    def test_refuses_base_and_outside_prefix_and_relative_paths(self):
        for override in ({"UF_ENV_NAME": "base"}, {"UF_ENV_PREFIX": "/opt/conda"},
                         {"UF_ENV_PREFIX": str(self.root / "other")}, {"TOOLS_ROOT": "relative"},
                         {"UF_FASTVIDEO_DIR": str(self.root / "another-checkout")}):
            with self.subTest(override=override), self.assertRaises(env.EnvironmentError):
                env.configured_paths(self.project, {**self.workspace_env, **override})

    def test_refuses_environment_symlink(self):
        tools = self.root / "tools"
        tools.mkdir()
        destination = self.root / "elsewhere"
        destination.mkdir()
        (tools / "conda-envs").symlink_to(destination, target_is_directory=True)
        with self.assertRaises(env.EnvironmentError):
            env.configured_paths(self.project, self.workspace_env)

    def prepare_checkout_fixture(self):
        paths = env.configured_paths(self.project, self.workspace_env)
        paths.fastvideo.mkdir(parents=True)
        (self.project / "configs").mkdir()
        (self.project / "configs" / "upstreams.lock.json").write_text(json.dumps({
            "schema_version": 1, "repositories": [{"name": "FastVideo", "commit": "a" * 40,
            "url": "https://github.com/hao-ai-lab/FastVideo", "patches": []}]}))
        (paths.fastvideo / "pyproject.toml").write_text(
            '[project]\ndependencies = [\n "torch==2.12.0",\n "fastvideo-kernel==0.3.5; sys_platform == \'linux\'",\n]\n'
            '[project.optional-dependencies]\nfasth3 = [\n "fastvideo-kernel==0.3.5; sys_platform == \'linux\'",\n]\n'
            '# UV_TORCH_BACKEND=cu126\n# UV_TORCH_BACKEND=cu130\n# flash-attn==2.8.1\n')
        return paths

    def test_checkout_accepts_exact_clean_official_source(self):
        paths = self.prepare_checkout_fixture()
        with patch.object(env, "_read_command", side_effect=[str(paths.fastvideo), "a" * 40,
                          "https://github.com/hao-ai-lab/FastVideo.git", ""]):
            result = env.verify_checkout(paths)
        self.assertEqual(result["torch_pin"], "2.12.0")
        self.assertEqual(result["kernel_pin"], "0.3.5")
        self.assertEqual(result["supported_backends"], ["cu126", "cu130"])

    def test_checkout_refuses_wrong_revision_or_dirty_tree(self):
        paths = self.prepare_checkout_fixture()
        for responses in ([str(paths.fastvideo), "b" * 40],
                          [str(paths.fastvideo), "a" * 40, "https://github.com/hao-ai-lab/FastVideo", " M pyproject.toml"]):
            with self.subTest(responses=responses), patch.object(env, "_read_command", side_effect=responses):
                with self.assertRaises(env.EnvironmentError):
                    env.verify_checkout(paths)

    def test_gpu_gate_fails_on_cpu_even_with_successful_imports(self):
        probe = {"python_version": [3, 12, 0], "imports": {"torch": True},
                 "versions": {"torch": "2.12.0+cu126"}, "cuda_available": False,
                 "gpus": [], "attention_api_available": True}
        failures = env.validate_probe(probe, 4, "2.12.0")
        self.assertIn("CUDA is unavailable", failures)
        self.assertIn("Expected exactly 4 visible GPUs", failures)

    def test_gpu_gate_accepts_matching_hardware_and_rejects_torch_drift(self):
        probe = {"python_version": [3, 12, 1], "imports": {"torch": True},
                 "versions": {"torch": "2.12.0+cu126"}, "cuda_available": True,
                 "gpus": [{"name": "NVIDIA H100 80GB HBM3"}] * 4, "attention_api_available": True,
                 "attention_backward_passed": True, "native_kernel_forward_passed": True}
        self.assertEqual(env.validate_probe(probe, 4, "2.12.0"), [])
        self.assertTrue(env.validate_probe(probe, 4, "2.11.0"))

    def valid_version_probe(self, attention="sdpa"):
        return {"python_version": [3, 12, 1], "imports": {"torch": True,
                "fastvideo_kernel._C.fastvideo_kernel_ops": True},
                "versions": {"torch": "2.12.0+cu126", "fastvideo-kernel": "0.3.5",
                             "flash-attn": "2.8.1", "flash-attn-3": "3.0.1"},
                "cuda_available": True, "gpus": [{"name": "NVIDIA H100"}],
                "attention_api_available": True, "attention_backward_passed": True,
                "native_kernel_forward_passed": True, "attention_backend": attention,
                "fa3_no_pad_imported": True, "fastvideo_varlen_fa_version": "3",
                "attention_varlen_backward_passed": True}

    def valid_cpu_probe(self, paths):
        return {"python_version": [3, 12, 1],
                "imports": {name: True for name in env.CPU_IMPORT_MODULES},
                "versions": {"torch": "2.12.0+cu126", "fastvideo-kernel": "0.3.5",
                             "flash-attn": "2.8.1", "flash-attn-3": "3.0.1"},
                "fastvideo_origin": str(paths.fastvideo / "fastvideo" / "__init__.py")}

    def test_cpu_execute_uses_project_cwd_and_reports_only_cpu_scope(self):
        paths = env.configured_paths(self.project, self.workspace_env)
        paths.python.parent.mkdir(parents=True)
        paths.python.write_text("# The interpreter is not executed in this test.\n")
        reviewed = {"torch_pin": "2.12.0", "kernel_pin": "0.3.5", "flash_attn_pin": "2.8.1"}
        for attention in ("sdpa", "fa2", "fa3"):
            with self.subTest(attention=attention):
                args = type("Args", (), {"execute": True, "static": False, "cpu": True,
                                         "attention": attention, "expected_gpus": 4})()
                raw = "UF_PROBE_JSON=" + json.dumps(self.valid_cpu_probe(paths))
                with patch.dict("os.environ", {}, clear=True), patch.object(
                    env, "verify_checkout", return_value=dict(reviewed)), patch.object(
                    env, "verify_fa3_checkout", return_value={"version": "3.0.1"}), patch.object(
                    env, "_read_command", return_value=raw) as read, patch.object(env, "validate_probe") as gpu_validate:
                    report = env.preflight(paths, args)
                self.assertTrue(report["passed"])
                self.assertEqual(report["mode"], "cpu-executed")
                self.assertEqual(report["scope"], "cpu-readiness-only")
                self.assertFalse(report["gpu_checked"])
                self.assertTrue(report["deferred_checks"])
                self.assertIn("fastvideo_kernel._C.fastvideo_kernel_ops", report["deferred_imports"])
                self.assertEqual("flash_attn_interface" in report["deferred_imports"], attention == "fa3")
                self.assertEqual(read.call_args.kwargs["cwd"], paths.project)
                command = read.call_args.args[0]
                self.assertEqual(command[:3], [str(paths.python), "-c", env.CPU_PROBE])
                expected = {"torch": "2.12.0", "fastvideo-kernel": "0.3.5"}
                if attention in ("fa2", "fa3"):
                    expected["flash-attn"] = "2.8.1"
                if attention == "fa3":
                    expected["flash-attn-3"] = "3.0.1"
                self.assertEqual(json.loads(command[3]), expected)
                self.assertEqual(report["expected_versions"], expected)
                self.assertEqual(read.call_args.kwargs["child_env"]["XDG_CACHE_HOME"],
                                 str(self.root / ".workspace-env" / "cache"))
                gpu_validate.assert_not_called()

    def test_cpu_gate_rejects_missing_import_versions_python_and_wrong_origin(self):
        paths = env.configured_paths(self.project, self.workspace_env)
        pins = {"fastvideo-kernel": "0.3.5", "flash-attn": "2.8.1", "flash-attn-3": "3.0.1"}
        self.assertEqual(env.validate_cpu_probe(self.valid_cpu_probe(paths), paths, "2.12.0", pins), [])
        for name in env.CPU_IMPORT_MODULES:
            with self.subTest(missing_import=name):
                probe = self.valid_cpu_probe(paths)
                del probe["imports"][name]
                self.assertIn("Required CPU package imports failed", env.validate_cpu_probe(probe, paths, "2.12.0", pins))
        for package in ("torch", *pins):
            for version in (None, "0.0.0"):
                with self.subTest(package=package, version=version):
                    probe = self.valid_cpu_probe(paths)
                    probe["versions"][package] = version
                    self.assertTrue(env.validate_cpu_probe(probe, paths, "2.12.0", pins))
        for origin in (None, "fastvideo/__init__.py", str(self.project / "fastvideo" / "__init__.py")):
            with self.subTest(origin=origin):
                probe = self.valid_cpu_probe(paths)
                probe["fastvideo_origin"] = origin
                self.assertIn("FastVideo editable import origin does not match the locked checkout",
                              env.validate_cpu_probe(probe, paths, "2.12.0", pins))
        probe = self.valid_cpu_probe(paths)
        probe["python_version"] = [3, 11, 0]
        self.assertIn("Project Python is not 3.12", env.validate_cpu_probe(probe, paths, "2.12.0", pins))

    def test_required_package_versions_cannot_be_missing_or_mismatched(self):
        pins = {"fastvideo-kernel": "0.3.5", "flash-attn": "2.8.1", "flash-attn-3": "3.0.1"}
        self.assertEqual(env.validate_probe(self.valid_version_probe(), 1, "2.12.0", package_pins=pins), [])
        for package in pins:
            for value in (None, "0.0.0"):
                with self.subTest(package=package, installed=value):
                    probe = self.valid_version_probe()
                    if value is None:
                        del probe["versions"][package]
                    else:
                        probe["versions"][package] = value
                    failures = env.validate_probe(probe, 1, "2.12.0", package_pins=pins)
                    self.assertTrue(any(package in error for error in failures), failures)

    def test_preflight_selects_required_package_pins_and_reports_expected_versions(self):
        paths = env.configured_paths(self.project, self.workspace_env)
        paths.python.parent.mkdir(parents=True)
        paths.python.write_text("# The interpreter is not executed in this test.\n")
        reviewed = {"torch_pin": "2.12.0", "kernel_pin": "0.3.5", "flash_attn_pin": "2.8.1"}
        expected = {"sdpa": {"torch": "2.12.0", "fastvideo-kernel": "0.3.5"},
                    "fa2": {"torch": "2.12.0", "fastvideo-kernel": "0.3.5", "flash-attn": "2.8.1"},
                    "fa3": {"torch": "2.12.0", "fastvideo-kernel": "0.3.5",
                            "flash-attn": "2.8.1", "flash-attn-3": "3.0.1"}}
        for attention in expected:
            with self.subTest(attention=attention):
                args = type("Args", (), {"execute": True, "static": False, "attention": attention, "expected_gpus": 1})()
                raw = "UF_PROBE_JSON=" + json.dumps(self.valid_version_probe(attention))
                with patch.object(env, "verify_checkout", return_value=dict(reviewed)), patch.object(
                    env, "verify_fa3_checkout", return_value={"version": "3.0.1"}), patch.object(env, "_read_command", return_value=raw):
                    report = env.preflight(paths, args)
                self.assertTrue(report["passed"])
                self.assertEqual(report["expected_versions"], expected[attention])

    def test_kernel_failure_cannot_pass_gpu_preflight(self):
        probe = {"python_version": [3, 12, 1], "imports": {"torch": True},
                 "versions": {"torch": "2.12.0+cu126"}, "cuda_available": True,
                 "gpus": [{"name": "NVIDIA H100"}] * 4, "attention_api_available": True,
                 "attention_backward_passed": False, "native_kernel_forward_passed": True}
        self.assertIn("Selected attention forward/backward smoke failed", env.validate_probe(probe, 4, "2.12.0"))

    def test_import_success_and_attention_success_cannot_hide_native_kernel_failure(self):
        probe = {"python_version": [3, 12, 1], "imports": {"torch": True,
                 "fastvideo_kernel._C.fastvideo_kernel_ops": True},
                 "versions": {"torch": "2.12.0+cu126", "fastvideo-kernel": "0.3.5"},
                 "cuda_available": True, "gpus": [{"name": "NVIDIA H100"}],
                 "attention_api_available": True, "attention_backward_passed": True,
                 "native_kernel_forward_passed": False}
        self.assertIn("Native kernel direct RMSNorm/LayerNorm forward smoke failed",
                      env.validate_probe(probe, 1, "2.12.0"))
        probe["native_kernel_forward_passed"] = True
        self.assertEqual(env.validate_probe(probe, 1, "2.12.0"), [])

    def test_fa3_plan_uses_the_locked_hopper_source_without_execution(self):
        paths = env.configured_paths(self.project, self.workspace_env)
        with patch.object(env.subprocess, "run") as run:
            commands = env.installation_plan(paths, "cu126", "fa3", None)
        self.assertEqual(commands[-1][-1], str(self.project / "third_party" / "flash-attention" / "hopper"))
        self.assertIn("--no-build-isolation", commands[-1])
        run.assert_not_called()

    def test_fa3_installs_the_pinned_fa2_dependency_before_hopper(self):
        paths = env.configured_paths(self.project, self.workspace_env)
        commands = env.installation_plan(paths, "cu126", "fa3", {"flash_attn_pin": "2.8.1"})
        fa2 = next(index for index, command in enumerate(commands) if "flash-attn==2.8.1" in command)
        fa3 = next(index for index, command in enumerate(commands)
                   if str(self.project / "third_party/flash-attention/hopper") in command)
        self.assertLess(fa2, fa3)
        self.assertIn("--no-build-isolation", commands[fa2])

    def make_attention_wheel(self, name, version):
        distribution = name.replace("-", "_")
        wheel = self.root / f"{distribution}-{version}-cp312-cp312-linux_x86_64.whl"
        with zipfile.ZipFile(wheel, "w") as archive:
            archive.writestr(f"{distribution}-{version}.dist-info/METADATA",
                             f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n\n")
        return wheel

    def test_local_attention_wheels_replace_both_source_install_steps(self):
        paths = env.configured_paths(self.project, self.workspace_env)
        fa2 = self.make_attention_wheel("flash_attn", "2.8.1")
        fa3 = self.make_attention_wheel("flash_attn_3", "3.0.1")
        self.assertEqual(env.verify_wheel(fa2, "flash-attn", "2.8.1", "--fa2-wheel")["version"], "2.8.1")
        self.assertEqual(env.verify_wheel(fa3, "flash-attn-3", "3.0.1", "--fa3-wheel")["version"], "3.0.1")
        commands = env.installation_plan(paths, "cu126", "fa3", {"flash_attn_pin": "2.8.1"},
                                         fa2_wheel=fa2, fa3_wheel=fa3)
        fa2_index = next(index for index, command in enumerate(commands) if str(fa2) in command)
        fa3_index = next(index for index, command in enumerate(commands) if str(fa3) in command)
        self.assertLess(fa2_index, fa3_index)
        self.assertFalse(any("flash-attn==2.8.1" in command for command in commands))
        self.assertFalse(any(str(self.project / "third_party/flash-attention/hopper") in command for command in commands))

    def test_attention_wheel_dry_run_does_not_read_artifacts(self):
        output = io.StringIO()
        with patch.dict("os.environ", {}, clear=True), patch.object(env.zipfile, "ZipFile") as archive:
            with patch.object(env.subprocess, "run") as run, redirect_stdout(output):
                status = env.main(["install", "--project-root", str(self.project), "--attention", "fa3",
                                   "--fa2-wheel", str(self.root / "missing-fa2.whl"),
                                   "--fa3-wheel", str(self.root / "missing-fa3.whl")])
        self.assertEqual(status, 0)
        archive.assert_not_called()
        run.assert_not_called()
        self.assertFalse(json.loads(output.getvalue())["fa3_wheel"]["verified"])

    def test_fa3_wheel_rejects_a_different_attention_choice(self):
        paths = env.configured_paths(self.project, self.workspace_env)
        for attention in ("sdpa", "fa2"):
            args = type("Args", (), {"execute": False, "torch_backend": "cu126", "attention": attention,
                                     "fa3_wheel": self.root / "not-read.whl"})()
            with self.subTest(attention=attention), self.assertRaisesRegex(env.EnvironmentError, "requires --attention fa3"):
                env.install(paths, args)

    def test_attention_wheels_reject_missing_files(self):
        for name, version, argument in (("flash-attn", "2.8.1", "--fa2-wheel"),
                                        ("flash-attn-3", "3.0.1", "--fa3-wheel")):
            with self.subTest(name=name), self.assertRaisesRegex(env.EnvironmentError, "existing wheel file"):
                env.verify_wheel(self.root / "missing.whl", name, version, argument)

    def test_wrong_attention_metadata_blocks_execute_without_installation(self):
        paths = env.configured_paths(self.project, self.workspace_env)
        cases = (("fa2_wheel", "wrong-name", "2.8.1"), ("fa2_wheel", "flash-attn", "2.7.4"),
                 ("fa3_wheel", "wrong-name", "3.0.1"), ("fa3_wheel", "flash-attn-3", "3.0.0b1"))
        for argument, name, version in cases:
            with self.subTest(argument=argument, name=name, version=version):
                options = {"execute": True, "torch_backend": "cu126", "attention": "fa3",
                           "fa2_wheel": None, "fa3_wheel": None}
                options[argument] = self.make_attention_wheel(name, version)
                args = type("Args", (), options)()
                with patch.dict("os.environ", {}, clear=True), patch.object(env, "glibc_version", return_value=None):
                    with patch.object(env, "verify_checkout", return_value={"supported_backends": ["cu126"],
                        "flash_attn_pin": "2.8.1"}), patch.object(env, "verify_fa3_checkout", return_value={"version": "3.0.1"}):
                        with patch.object(env.subprocess, "run") as run:
                            with self.assertRaisesRegex(env.EnvironmentError, "METADATA Name/Version"):
                                env.install(paths, args)
                            run.assert_not_called()
                self.assertFalse(paths.prefix.exists())

    def test_fa3_requires_reviewed_fa2_pin_before_any_installation(self):
        paths = env.configured_paths(self.project, self.workspace_env)
        args = type("Args", (), {"execute": True, "torch_backend": "cu126", "attention": "fa3"})()
        with patch.dict("os.environ", {}, clear=True), patch.object(env, "glibc_version", return_value=None):
            with patch.object(env, "verify_checkout", return_value={"supported_backends": ["cu126"],
                              "flash_attn_pin": None}), patch.object(env, "verify_fa3_checkout", return_value={}):
                with patch.object(env.subprocess, "run") as run:
                    with self.assertRaisesRegex(env.EnvironmentError, "FlashAttention installation pin"):
                        env.install(paths, args)
                    run.assert_not_called()
        self.assertFalse(paths.prefix.exists())

    def test_fixed_length_success_cannot_hide_fa3_varlen_failure(self):
        probe = {"python_version": [3, 12, 1], "imports": {"torch": True, "fa3_no_pad": True},
                 "versions": {"torch": "2.12.0+cu126"}, "cuda_available": True,
                 "gpus": [{"name": "NVIDIA H100"}], "attention_api_available": True,
                 "attention_backward_passed": True, "attention_backend": "fa3",
                 "native_kernel_forward_passed": True,
                 "fa3_no_pad_imported": True, "fastvideo_varlen_fa_version": "3",
                 "attention_varlen_backward_passed": False}
        self.assertIn("FA3 masked varlen forward/backward smoke failed", env.validate_probe(probe, 1, "2.12.0"))
        probe["attention_varlen_backward_passed"] = True
        self.assertEqual(env.validate_probe(probe, 1, "2.12.0"), [])
        probe["fastvideo_varlen_fa_version"] = "2"
        self.assertIn("FastVideo no-pad module did not import with FA3 varlen selected",
                      env.validate_probe(probe, 1, "2.12.0"))

    def make_kernel_wheel(self, name="fastvideo-kernel", version="0.3.5"):
        wheel = self.root / "fastvideo_kernel-0.3.5-cp312-cp312-linux_x86_64.whl"
        with zipfile.ZipFile(wheel, "w") as archive:
            archive.writestr("fastvideo_kernel-0.3.5.dist-info/METADATA",
                             f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n\n")
        return wheel

    def test_native_kernel_wheel_is_an_explicit_full_install_dependency(self):
        paths = env.configured_paths(self.project, self.workspace_env)
        wheel = self.make_kernel_wheel(name="fastvideo_kernel")
        self.assertEqual(env.verify_kernel_wheel(wheel, "0.3.5")["version"], "0.3.5")
        commands = env.installation_plan(paths, "cu126", "sdpa", None, wheel)
        full_install = next(command for command in commands if "-e" in command)
        self.assertIn(str(paths.fastvideo), full_install)
        self.assertIn(str(wheel), full_install)

    def test_old_glibc_without_native_wheel_fails_before_installation(self):
        paths = env.configured_paths(self.project, self.workspace_env)
        args = type("Args", (), {"execute": True, "torch_backend": "cu126", "attention": "sdpa",
                                 "kernel_wheel": None})()
        with patch.dict("os.environ", {}, clear=True), patch.object(env, "verify_checkout", return_value={
            "kernel_pin": "0.3.5", "supported_backends": ["cu126"]}), patch.object(env, "glibc_version", return_value=(2, 31)):
            with patch.object(env.subprocess, "run") as run:
                with self.assertRaisesRegex(env.EnvironmentError, "source-built native"):
                    env.install(paths, args)
                run.assert_not_called()
        self.assertFalse(paths.prefix.exists())

    def test_wrong_native_wheel_metadata_is_rejected_without_installation(self):
        paths = env.configured_paths(self.project, self.workspace_env)
        for name, version in (("another-kernel", "0.3.5"), ("fastvideo-kernel", "0.3.4")):
            with self.subTest(name=name, version=version):
                wheel = self.make_kernel_wheel(name, version)
                args = type("Args", (), {"execute": True, "torch_backend": "cu126", "attention": "sdpa",
                                         "kernel_wheel": wheel})()
                with patch.dict("os.environ", {}, clear=True), patch.object(env, "verify_checkout", return_value={
                    "kernel_pin": "0.3.5", "supported_backends": ["cu126"]}):
                    with patch.object(env.subprocess, "run") as run:
                        with self.assertRaisesRegex(env.EnvironmentError, "METADATA Name/Version"):
                            env.install(paths, args)
                        run.assert_not_called()
                self.assertFalse(paths.prefix.exists())

    def test_unknown_or_non_linux_libc_is_not_guessed(self):
        with patch.object(env.sys, "platform", "darwin"), patch.object(env.os, "confstr") as confstr:
            self.assertIsNone(env.glibc_version())
            confstr.assert_not_called()
        with patch.object(env.sys, "platform", "linux"), patch.object(env.os, "confstr", return_value="musl"):
            self.assertIsNone(env.glibc_version())

    def prepare_fa3_git_fixture(self):
        """Tiny local Git repositories; no downloads or package dependencies."""
        paths = env.configured_paths(self.project, self.workspace_env)
        checkout = self.project / "third_party" / "flash-attention"
        # Older security-backported Git ignores modern config environment
        # overrides and may reject AFS directories whose reported UID differs
        # from the process UID. Use an isolated XDG config for these exact
        # fixture paths, leaving HOME and the shared project config untouched.
        xdg = self.root / ".git-test-xdg"
        (xdg / "git").mkdir(parents=True)
        project_git_config = Path(__file__).resolve().parents[1] / "configs" / "local-git" / "git" / "config"

        def quoted_git_path(path):
            return '"' + str(path).replace("\\", "\\\\").replace('"', '\\"') + '"'

        config_lines = []
        if project_git_config.is_file():
            config_lines.extend(["[include]", "\tpath = " + quoted_git_path(project_git_config)])
        config_lines.append("[safe]")
        for trusted in (checkout, checkout / "csrc" / "cutlass", checkout / "csrc" / "composable_kernel"):
            config_lines.append("\tdirectory = " + quoted_git_path(trusted))
        (xdg / "git" / "config").write_text("\n".join(config_lines) + "\n")
        git_environment = patch.dict("os.environ", {
            "UF_GIT_CONFIG_HOME": str(xdg), "XDG_CONFIG_HOME": str(xdg)})
        git_environment.start()
        self.addCleanup(git_environment.stop)
        (checkout / "hopper").mkdir(parents=True)
        (checkout / "hopper" / "setup.py").write_text(
            'def get_package_version():\n'
            '    with open(Path(this_dir) / "__init__.py", "r") as source:\n'
            '        version = ast.literal_eval(source.read().split("=", 1)[1].strip())\n'
            '    return version\n'
            'setup(version=get_package_version())\n')
        (checkout / "hopper" / "__init__.py").write_text('__version__ = "3.0.1"\n')

        def git(root, *args):
            result = subprocess.run(["git", "-C", str(root), *args], check=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            return result.stdout.strip()

        git(checkout, "init", "--quiet")
        git(checkout, "remote", "add", "origin", "https://github.com/Dao-AILab/flash-attention.git")
        cutlass = checkout / "csrc" / "cutlass"
        cutlass.mkdir(parents=True)
        git(cutlass, "init", "--quiet")
        (cutlass / "header.h").write_text("// pinned CUTLASS fixture\n")
        git(cutlass, "add", "header.h")
        git(cutlass, "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
            "commit", "--quiet", "-m", "CUTLASS fixture")
        cutlass_commit = git(cutlass, "rev-parse", "HEAD")
        (checkout / ".gitmodules").write_text(
            '[submodule "csrc/cutlass"]\n\tpath = csrc/cutlass\n\turl = https://github.com/NVIDIA/cutlass.git\n'
            '[submodule "csrc/composable_kernel"]\n\tpath = csrc/composable_kernel\n'
            '\turl = https://github.com/ROCm/composable_kernel.git\n')
        git(checkout, "add", "hopper/setup.py", "hopper/__init__.py", ".gitmodules")
        git(checkout, "update-index", "--add", "--cacheinfo", "160000", cutlass_commit, "csrc/cutlass")
        git(checkout, "update-index", "--add", "--cacheinfo", "160000", cutlass_commit, "csrc/composable_kernel")
        git(checkout, "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
            "commit", "--quiet", "-m", "FA3 fixture with an uninitialized ROCm dependency")
        parent_commit = git(checkout, "rev-parse", "HEAD")
        (self.project / "configs").mkdir()
        (self.project / "configs" / "upstreams.lock.json").write_text(json.dumps({
            "schema_version": 1, "repositories": [{"name": "flash-attention", "commit": parent_commit,
            "url": "https://github.com/Dao-AILab/flash-attention.git"}]}))
        return paths, checkout, cutlass, cutlass_commit, git

    @unittest.skipUnless(shutil.which("git"), "Git is required for the source-verification integration fixture")
    def test_fa3_allows_uninitialized_unrelated_rocm_but_refuses_wrong_cutlass(self):
        paths, checkout, cutlass, expected, git = self.prepare_fa3_git_fixture()
        self.assertFalse((checkout / "csrc" / "composable_kernel").exists())
        reviewed = env.verify_fa3_checkout(paths)
        self.assertEqual(reviewed["cutlass_commit"], expected)
        self.assertEqual(reviewed["version"], "3.0.1")
        # An unrelated, partially initialized clone at another revision must
        # also be ignored, without weakening the required CUTLASS gate.
        rocm = checkout / "csrc" / "composable_kernel"
        rocm.mkdir()
        git(rocm, "init", "--quiet")
        (rocm / "irrelevant.txt").write_text("unrelated ROCm dependency\n")
        git(rocm, "add", "irrelevant.txt")
        git(rocm, "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
            "commit", "--quiet", "-m", "Unrelated revision")
        self.assertNotEqual(git(rocm, "rev-parse", "HEAD"), expected)
        self.assertEqual(env.verify_fa3_checkout(paths)["cutlass_commit"], expected)
        # A commit only in the required dependency must not be hidden by the
        # parent's --ignore-submodules=all status check.
        (cutlass / "header.h").write_text("// wrong CUTLASS revision\n")
        git(cutlass, "add", "header.h")
        git(cutlass, "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
            "commit", "--quiet", "-m", "Wrong CUTLASS revision")
        with self.assertRaisesRegex(env.EnvironmentError, "CUTLASS HEAD"):
            env.verify_fa3_checkout(paths)

    @unittest.skipUnless(shutil.which("git"), "Git is required for the source-verification integration fixture")
    def test_fa3_refuses_dirty_required_cutlass(self):
        paths, _, cutlass, _, _ = self.prepare_fa3_git_fixture()
        (cutlass / "header.h").write_text("// local modification\n")
        with self.assertRaisesRegex(env.EnvironmentError, "required CUTLASS"):
            env.verify_fa3_checkout(paths)

    @unittest.skipUnless(shutil.which("git"), "Git is required for the source-verification integration fixture")
    def test_fa3_refuses_parent_index_gitlink_changes(self):
        paths, checkout, _, _, git = self.prepare_fa3_git_fixture()
        git(checkout, "update-index", "--cacheinfo", "160000", "b" * 40, "csrc/composable_kernel")
        with self.assertRaisesRegex(env.EnvironmentError, "changes in flash-attention"):
            env.verify_fa3_checkout(paths)

    def test_runtime_caches_preserve_hf_pip_home_and_existing_settings(self):
        paths = env.configured_paths(self.project, self.workspace_env)
        current = {"HOME": "/unchanged-home", "HF_HOME": "/existing-hf", "PIP_CACHE_DIR": "/root/.cache/pip",
                   "CONDA_ENVS_PATH": "/existing-envs", "TRITON_CACHE_DIR": "/existing-triton"}
        with patch.dict("os.environ", current, clear=True):
            child = env.runtime_environment(paths)
        for key, value in current.items():
            self.assertEqual(child[key], value)
        self.assertEqual(child["CONDA_REGISTER_ENVS"], "false")
        self.assertTrue(child["UV_CACHE_DIR"].startswith(str(self.root)))
        self.assertEqual(child["FLASH_ATTENTION_HOME"], str(self.root / ".workspace-env/cache/flash-attention"))
        self.assertEqual(child["FLASHINFER_WORKSPACE_BASE"], str(self.root / ".workspace-env"))
        self.assertEqual(child["CUTE_DSL_CACHE_DIR"], str(self.root / ".workspace-env/cache/cute-dsl"))
        self.assertEqual(child["TORCHINDUCTOR_CACHE_DIR"], str(self.root / ".workspace-env/cache/torchinductor"))
        self.assertEqual(child["MPLCONFIGDIR"], str(self.root / ".workspace-env/cache/matplotlib"))
        self.assertNotIn("FLASHINFER_CACHE_DIR", child)
        self.assertFalse((self.root / ".workspace-env").exists())

    def test_runtime_flashinfer_and_cute_cache_defaults_preserve_existing_locations(self):
        paths = env.configured_paths(self.project, self.workspace_env)
        current = {"FLASHINFER_WORKSPACE_BASE": "/existing-flashinfer", "CUTE_DSL_CACHE_DIR": "/existing-cute",
                   "TORCHINDUCTOR_CACHE_DIR": "/existing-torchinductor", "MPLCONFIGDIR": "/existing-matplotlib"}
        with patch.dict("os.environ", current, clear=True):
            child = env.runtime_environment(paths)
        for key, value in current.items():
            self.assertEqual(child[key], value)
        self.assertNotIn("FLASHINFER_CACHE_DIR", child)

    def make_compiler_fixture(self, prefix, executable=True):
        compilers = {}
        for variable, name in (("CC", "x86_64-conda-linux-gnu-gcc"), ("CXX", "x86_64-conda-linux-gnu-g++")):
            path = prefix / "bin" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("#!/bin/sh\nexit 0\n")
            path.chmod(0o755 if executable else 0o644)
            compilers[variable] = str(path)
        return compilers

    def test_runtime_jit_compiler_defaults_preserve_overrides_and_parent_environment(self):
        paths = env.configured_paths(self.project, self.workspace_env)
        build = paths.tools / "conda-envs" / "ultrafast-wan-build"
        defaults = self.make_compiler_fixture(build)
        current = {key: value for key, value in os.environ.items() if key not in ("CC", "CXX", "UF_BUILD_PREFIX")}
        for overrides in ({}, {"CC": "/explicit/compiler", "CXX": ""}):
            with self.subTest(overrides=overrides), patch.dict(os.environ, {**current, **overrides}, clear=True):
                before = dict(os.environ)
                child = env.runtime_environment(paths)
                self.assertEqual(dict(os.environ), before)
                self.assertEqual(child["UF_BUILD_PREFIX"], str(build))
                for key in ("CC", "CXX"):
                    self.assertEqual(child[key], overrides.get(key, defaults[key]))
                for key in ("PATH", "CUDA_HOME", "LD_LIBRARY_PATH", "HOME"):
                    self.assertEqual(child.get(key), before.get(key))

    @unittest.skipUnless(shutil.which("bash"), "Bash is required for shell/Python defaults parity")
    def test_shell_and_python_jit_compiler_defaults_have_the_same_priority(self):
        script = self.project / "scripts/lib/common.sh"
        script.parent.mkdir(parents=True)
        source = (Path(__file__).resolve().parents[1] / "scripts/lib/common.sh").read_text()
        # Isolate the external workspace hook, including when these tests run
        # on the actual server; exercise the copied uf_init implementation.
        source = source.replace(
            'local workspace_activation="${UF_WORKSPACE_ACTIVATION:-${WORKSPACE_ROOT:-$(dirname "$PROJECT_ROOT")}/activate.sh}"',
            'local workspace_activation="' + str(self.root / "missing-activation.sh") + '"')
        script.write_text(source)
        (self.project / "configs").mkdir()
        (self.project / "configs/upstreams.lock.json").write_text(json.dumps({"repositories": [{"name": "FastVideo"}]}))
        tools = Path(self.workspace_env["TOOLS_ROOT"])
        self.make_compiler_fixture(tools / "conda-envs/ultrafast-wan-build")
        alternate = tools / "conda-envs/alternate-build"
        self.make_compiler_fixture(alternate)
        nonexecutable = tools / "conda-envs/nonexecutable-build"
        self.make_compiler_fixture(nonexecutable, executable=False)
        self.make_compiler_fixture(self.project / ".runtime/build")
        base = {key: value for key, value in os.environ.items()
                if not key.startswith(("UF_", "GIT_CONFIG_", "WORKSPACE_"))
                and key not in ("PROJECT_ROOT", "TOOLS_ROOT", "CC", "CXX")}
        keys = ("UF_BUILD_PREFIX", "CC", "CXX", "PATH", "CUDA_HOME", "LD_LIBRARY_PATH", "HOME")
        report = "import json, os; print(json.dumps({key: os.environ.get(key) for key in " + repr(keys) + "}))"
        cases = (
            ("managed-default", {}, True),
            ("explicit-build", {"UF_BUILD_PREFIX": str(alternate)}, True),
            ("explicit-compilers", {"CC": "/explicit/compiler", "CXX": ""}, True),
            ("missing-toolchain", {"UF_BUILD_PREFIX": str(tools / "conda-envs/missing-build")}, True),
            ("nonexecutable-toolchain", {"UF_BUILD_PREFIX": str(nonexecutable)}, True),
            ("portable-default", {}, False),
        )
        for name, overrides, managed in cases:
            current = {**base, **(self.workspace_env if managed else {}), **overrides}
            with self.subTest(case=name), patch.dict(os.environ, current, clear=True):
                paths = env.configured_paths(self.project)
                child = env.runtime_environment(paths)
                result = subprocess.run(
                    ["bash", "-e", "-c", 'source "$1"\nuf_init "$0"\n"$2" -c "$3"',
                     "jit-defaults-test", str(script), sys.executable, report],
                    env=current, check=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                self.assertEqual(json.loads(result.stdout), {key: child.get(key) for key in keys})
                if name in ("missing-toolchain", "nonexecutable-toolchain"):
                    self.assertNotIn("CC", child)
                    self.assertNotIn("CXX", child)

    def test_execute_rejects_unreviewed_backend_without_installation(self):
        paths = self.prepare_checkout_fixture()
        args = type("Args", (), {"execute": True, "torch_backend": "cu999", "attention": "sdpa"})()
        with patch.dict("os.environ", {}, clear=True), patch.object(env, "verify_checkout", return_value={
            "supported_backends": ["cu126"], "flash_attn_pin": "2.8.1"}), patch.object(env.subprocess, "run") as run:
            with self.assertRaises(env.EnvironmentError):
                env.install(paths, args)
        run.assert_not_called()
        self.assertFalse(paths.prefix.exists())


if __name__ == "__main__":
    unittest.main()
