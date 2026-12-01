"""Offline asset preparation gates; never import HF Hub or download weights."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("prepare_model_assets", ROOT / "tools/prepare_model_assets.py")
assets = importlib.util.module_from_spec(spec)
spec.loader.exec_module(assets)


def git_blob_sha1(content):
    return hashlib.sha1(b"blob " + str(len(content)).encode("ascii") + b"\0" + content).hexdigest()


class ModelAssetTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.workspace = Path(temporary.name).resolve()
        self.project = self.workspace / "project"
        self.project.mkdir()
        root_patch = patch.object(assets, "ROOT", self.project)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        self.settings = {"WORKSPACE_ROOT": str(self.workspace), "TOOLS_ROOT": str(self.workspace / "tools"),
                         "HF_HOME": str(self.workspace / "hf")}
        environment_patch = patch.dict(os.environ, self.settings, clear=True)
        environment_patch.start()
        self.addCleanup(environment_patch.stop)
        self.target = self.project / "artifacts/models/Wan2.1-T2V-1.3B-Diffusers"
        config_names = ["model_index.json", "scheduler/scheduler_config.json", "text_encoder/config.json",
                        "text_encoder/model.safetensors.index.json", "tokenizer/special_tokens_map.json",
                        "tokenizer/spiece.model", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json",
                        "transformer/config.json", "transformer/diffusion_pytorch_model.safetensors.index.json",
                        "vae/config.json"]
        self.config_contents = {name: b"{}\n" if name.endswith(".json") else b"tiny-tokenizer-fixture\n"
                                for name in config_names}
        files = []
        for name, content in self.config_contents.items():
            item = {"path": name, "size": len(content), "blob_id": git_blob_sha1(content)}
            if name in ("tokenizer/spiece.model", "tokenizer/tokenizer.json"):
                item.update({"lfs_sha256": hashlib.sha256(content).hexdigest(), "lfs_size": len(content)})
            files.append(item)
        # Only sizes represent the full teacher. No large fixture is allocated.
        for index in range(8):
            size = assets.TOTAL_SIZE - sum(item["size"] for item in files) if index == 7 else 0
            files.append({"path": "transformer/fixture-{:02d}.safetensors".format(index),
                          "size": size, "blob_id": "a" * 40})
        self.manifest = {"schema_version": 1, "repo": assets.REPO, "revision": assets.REVISION,
                         "license": "apache-2.0", "file_count": assets.FILE_COUNT,
                         "total_size_bytes": assets.TOTAL_SIZE, "files": files,
                         "source_metadata_sha256": "b" * 64}
        self.manifest_path = self.project / "configs/wan_teacher_assets.json"
        self.manifest_path.parent.mkdir()
        self.manifest_path.write_text(json.dumps(self.manifest))
        _, self.manifest_hash = assets.read_manifest(self.manifest_path)

    def interpreter_fixture(self):
        python = self.workspace / "tools/conda-envs/ultrafast-wan/bin/python"
        python.parent.mkdir(parents=True)
        python.write_text("# Mocked subprocess; this file is never executed.\n")
        return python

    def test_default_dry_run_has_no_subprocess_or_directory_writes(self):
        before = set(self.project.rglob("*"))
        output = io.StringIO()
        with patch.dict(os.environ, {"UF_EXECUTE": "1"}), patch.object(assets.subprocess, "run") as run:
            with redirect_stdout(output):
                self.assertEqual(assets.main([]), 0)
        report = json.loads(output.getvalue())
        self.assertEqual(report["mode"], "dry-run")
        self.assertEqual(report["revision"], assets.REVISION)
        self.assertEqual(report["selected_file_count"], 19)
        self.assertEqual(report["selected_size_bytes"], 28928887859)
        self.assertEqual(Path(report["target"]), self.target)
        self.assertFalse(report["gpu_checked"])
        self.assertFalse(report["token"])
        run.assert_not_called()
        self.assertEqual(set(self.project.rglob("*")), before)

    def test_configs_only_dry_run_selects_no_weight_files(self):
        output = io.StringIO()
        with patch.object(assets.subprocess, "run") as run, redirect_stdout(output):
            self.assertEqual(assets.main(["--configs-only"]), 0)
        report = json.loads(output.getvalue())
        self.assertTrue(report["configs_only"])
        self.assertEqual(set(report["files"]), set(self.config_contents))
        self.assertEqual(report["selected_file_count"], 11)
        self.assertFalse(any(name.endswith(".safetensors") for name in report["files"]))
        self.assertFalse(self.target.exists())
        run.assert_not_called()

    def test_configs_only_mock_execution_can_only_claim_partial_verification(self):
        python = self.interpreter_fixture()

        def download(command, **kwargs):
            self.assertEqual(command[:3], [str(python), "-c", assets.DOWNLOAD])
            request = json.loads(command[3])
            self.assertEqual(request["revision"], assets.REVISION)
            self.assertEqual(set(request["files"]), set(self.config_contents))
            self.assertEqual(kwargs["cwd"], self.project)
            for name in request["files"]:
                destination = Path(request["target"]) / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(self.config_contents[name])
            return subprocess.CompletedProcess(command, 0, stdout='UF_MODEL_DOWNLOAD={"huggingface_hub":"fixture","max_workers":2}\n', stderr="")

        with patch.object(assets.subprocess, "run", side_effect=download) as run, redirect_stdout(io.StringIO()):
            self.assertEqual(assets.main(["--configs-only", "--execute"]), 0)
        run.assert_called_once()
        receipt = json.loads((self.target / assets.RECEIPT).read_text())
        self.assertEqual(receipt["status"], "partial_downloaded_verified")
        self.assertEqual(receipt["scope"], "configs-tokenizer-only")
        self.assertTrue(receipt["partial"])
        self.assertFalse(receipt["full_asset_hashes_verified"])
        self.assertFalse(receipt["gpu_verified"])
        self.assertFalse(receipt["model_loaded"])
        self.assertEqual(len(receipt["verified_files"]), 11)
        self.assertFalse(list(self.target.rglob("*.safetensors")))

    def test_unsafe_and_symlink_targets_are_rejected_without_writes(self):
        outside = self.workspace / "outside"
        outside.mkdir()
        link = self.project / "escape"
        link.symlink_to(outside, target_is_directory=True)
        regular_file = self.project / "regular-file"
        regular_file.write_text("keep")
        before = set(self.project.rglob("*"))
        for target in (self.project, outside / "model", link / "model", regular_file):
            with self.subTest(target=target), patch.object(assets.subprocess, "run") as run:
                with self.assertRaises(assets.EnvironmentError), redirect_stdout(io.StringIO()):
                    assets.main(["--target", str(target)])
                run.assert_not_called()
                self.assertEqual(list(outside.iterdir()), [])
                self.assertEqual(set(self.project.rglob("*")), before)

    def test_nonempty_or_different_revision_targets_are_rejected(self):
        unknown = self.project / "unowned"
        unknown.mkdir()
        (unknown / "weights.bin").write_bytes(b"keep")
        owned = self.project / "owned"
        owned.mkdir()
        (owned / assets.RECEIPT).write_text(json.dumps({"repo": assets.REPO, "revision": "c" * 40,
                                                       "manifest_sha256": self.manifest_hash}))
        for target in (unknown, owned):
            before = {entry: entry.read_bytes() for entry in target.rglob("*") if entry.is_file()}
            with self.subTest(target=target), patch.object(assets.subprocess, "run") as run:
                with self.assertRaises(assets.EnvironmentError), redirect_stdout(io.StringIO()):
                    assets.main(["--target", str(target), "--execute"])
                run.assert_not_called()
                self.assertEqual({entry: entry.read_bytes() for entry in target.rglob("*") if entry.is_file()}, before)

    def test_non_object_existing_receipt_is_rejected_before_download(self):
        self.target.mkdir(parents=True)
        for value in ([], None, "invalid"):
            with self.subTest(value=value):
                (self.target / assets.RECEIPT).write_text(json.dumps(value))
                with patch.object(assets.subprocess, "run") as run:
                    with self.assertRaisesRegex(assets.EnvironmentError, "JSON object"):
                        assets.inspect_existing(self.target, self.manifest, self.manifest_hash)
                    run.assert_not_called()

    def test_git_blob_and_lfs_streaming_hashes_reject_same_size_corruption(self):
        target = self.project / "hashes"
        target.mkdir()
        content = b"small content fixture\n"
        files = []
        for name, lfs in (("config.json", False), ("weights.bin", True)):
            (target / name).write_bytes(content)
            item = {"path": name, "size": len(content), "blob_id": git_blob_sha1(content)}
            if lfs:
                item["lfs_sha256"] = hashlib.sha256(content).hexdigest()
            files.append(item)
        with redirect_stdout(io.StringIO()):
            verified = assets.verify_files(target, files)
        self.assertEqual([entry["algorithm"] for entry in verified], ["git-blob-sha1", "sha256"])
        for item in files:
            with self.subTest(algorithm=item["path"]):
                path = target / item["path"]
                path.write_bytes(b"x" * len(content))
                with self.assertRaisesRegex(assets.EnvironmentError, "content hash"), redirect_stdout(io.StringIO()):
                    assets.verify_files(target, [item])
                path.write_bytes(content)

    def test_execute_refuses_outside_workspace_hf_cache_before_any_write(self):
        self.interpreter_fixture()
        outside = self.workspace.parent / (self.workspace.name + "-outside-cache")
        for setting in ("HF_HOME", "HF_HUB_CACHE", "HF_XET_CACHE", "TMPDIR"):
            with self.subTest(setting=setting), patch.dict(os.environ, {setting: str(outside)}):
                with patch.object(assets.subprocess, "run") as run, redirect_stdout(io.StringIO()):
                    with self.assertRaisesRegex(assets.EnvironmentError, "inside WORKSPACE_ROOT"):
                        assets.main(["--execute"])
                run.assert_not_called()
                self.assertFalse(self.target.exists())
                self.assertFalse(outside.exists())
                self.assertFalse((self.workspace / ".workspace-env").exists())

    def test_signed_url_download_errors_are_not_exposed_in_output_or_receipt(self):
        self.interpreter_fixture()
        signed_url = "https://cdn.example/private?signature=must-not-leak"
        failure = subprocess.CompletedProcess([], 2,
            stdout=signed_url + '\nUF_MODEL_DOWNLOAD_ERROR={"error_type":"HfHubHTTPError","http_status":403}\n',
            stderr="download error headers and URL: " + signed_url)
        output, errors = io.StringIO(), io.StringIO()
        with patch.object(assets.subprocess, "run", return_value=failure) as run:
            with redirect_stdout(output), redirect_stderr(errors):
                with self.assertRaisesRegex(assets.EnvironmentError, "CPU model preparation failed") as raised:
                    assets.main(["--execute"])
        receipt_text = (self.target / assets.RECEIPT).read_text()
        self.assertNotIn(signed_url, output.getvalue() + errors.getvalue() + receipt_text + str(raised.exception))
        self.assertNotIn("must-not-leak", receipt_text)
        receipt = json.loads(receipt_text)
        self.assertEqual(receipt["status"], "failed")
        self.assertEqual(receipt["download_error_type"], "HfHubHTTPError")
        self.assertEqual(receipt["http_status"], 403)
        self.assertEqual(receipt["download_returncode"], 2)
        self.assertFalse(receipt["full_asset_hashes_verified"])
        self.assertEqual(run.call_args.kwargs["stdout"], subprocess.PIPE)
        self.assertEqual(run.call_args.kwargs["stderr"], subprocess.PIPE)
        self.assertEqual(list(self.target.iterdir()), [self.target / assets.RECEIPT])


if __name__ == "__main__":
    unittest.main()
