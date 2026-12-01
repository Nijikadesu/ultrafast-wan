"""Dependency-free checks for the Day 1 safety and command contract."""

import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch


PROJECT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("uf_day1", PROJECT / "src/ultrafast_wan/day1.py")
day1 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(day1)


class Day1ContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ultrafast-wan-day1-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "project"
        self.root.mkdir()
        for relative in (
            "configs/upstreams.lock.json", "configs/train/day1_smoke.json",
            "configs/infer/day1_student.json", "data/prompts/smoke_train.txt",
            "data/prompts/smoke_validation.json", "configs/wan_teacher_assets.json",
        ):
            output = self.root / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(PROJECT / relative, output)
        source_lock_path = self.root / "configs/upstreams.lock.json"
        source_lock = json.loads(source_lock_path.read_text())
        for repo in source_lock["repositories"]:
            repo["patches"] = []  # Source-patch semantics have separate real-Git tests.
        source_lock_path.write_text(json.dumps(source_lock))
        # Keep the real manifest's paths/identity, but use only tiny fixture
        # contents and matching sizes/digests. Never allocate teacher weights.
        manifest_path = self.root / "configs/wan_teacher_assets.json"
        manifest = json.loads(manifest_path.read_text())
        self.teacher_contents = {item["path"]: ("small fixture: " + item["path"] + "\n").encode("utf-8")
                                 for item in manifest["files"]}
        for item in manifest["files"]:
            content = self.teacher_contents[item["path"]]
            item["size"] = len(content)
            item["blob_id"] = hashlib.sha1(b"blob " + str(len(content)).encode("ascii") + b"\0" + content).hexdigest()
            if "lfs_sha256" in item:
                item["lfs_sha256"] = hashlib.sha256(content).hexdigest()
                item["lfs_size"] = len(content)
        manifest["total_size_bytes"] = sum(item["size"] for item in manifest["files"])
        manifest_path.write_text(json.dumps(manifest))
        clean = {key: value for key, value in os.environ.items()
                 if not key.startswith("UF_") and key != "PROJECT_ROOT"}
        clean.update({"PROJECT_ROOT": str(self.root), "UF_EXECUTE": "1"})
        self.environment = patch.dict(os.environ, clean, clear=True)
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def snapshot(self):
        return {str(path.relative_to(self.root)): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in self.root.rglob("*") if path.is_file()}

    def invoke(self, *argv):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            result = day1.main(list(argv))
        return result, stdout.getvalue(), stderr.getvalue()

    def prepare_model(self, relative="artifacts/models/Wan2.1-T2V-1.3B-Diffusers", complete=True):
        model = self.root / relative
        model.mkdir(parents=True)
        (model / "model_index.json").write_text("{}")
        for component in ("transformer", "vae", "text_encoder", "tokenizer"):
            (model / component).mkdir()
        if relative == "artifacts/models/Wan2.1-T2V-1.3B-Diffusers":
            for name, content in self.teacher_contents.items():
                if not complete and name.endswith(".safetensors"):
                    continue
                path = model / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
        return model

    def complete_receipt(self):
        raw = (self.root / "configs/wan_teacher_assets.json").read_bytes()
        manifest = json.loads(raw)
        verified = [{"path": item["path"], "size": item["size"],
                     "algorithm": "sha256" if "lfs_sha256" in item else "git-blob-sha1",
                     "digest": item.get("lfs_sha256", item["blob_id"])} for item in manifest["files"]]
        return {"schema_version": 1, "repo": manifest["repo"], "revision": manifest["revision"],
                "manifest_sha256": hashlib.sha256(raw).hexdigest(),
                "status": "downloaded_verified", "partial": False,
                "configs_only": False, "scope": "complete-teacher-files",
                "full_asset_hashes_verified": True, "verified_files": verified}

    @contextlib.contextmanager
    def mocked_verification(self):
        python = self.root / "fake-runtime/bin/python"
        python.parent.mkdir(parents=True, exist_ok=True)
        python.write_text("not executed")
        (self.root / "third_party/FastVideo").mkdir(parents=True, exist_ok=True)
        with patch.dict(os.environ, {"UF_PYTHON": str(python)}):
            ctx = day1.Context(day1.argparse.Namespace(execute=True))
            with contextlib.redirect_stdout(io.StringIO()), \
                    patch.object(day1, "verify_source", return_value={"commit": ctx.commit,
                        "declared_patches": [], "applied_patches": []}), \
                    patch.object(day1.subprocess, "Popen") as popen, \
                    patch.object(day1.subprocess, "run") as run, patch.object(ctx, "run") as gpu:
                yield ctx, gpu
                popen.assert_not_called()
                run.assert_not_called()

    def test_all_subcommands_are_non_mutating_dry_runs_even_with_uf_execute(self):
        before = self.snapshot()
        for command in ("preprocess", "smoke", "export", "infer"):
            with self.subTest(command=command):
                code, output, error = self.invoke(command)
                self.assertEqual(code, 0, error)
                self.assertIn("[dry-run complete]", output)
                self.assertNotIn("[run]", output)
                self.assertEqual(self.snapshot(), before)
                self.assertFalse((self.root / "runs").exists())
                self.assertFalse((self.root / "artifacts").exists())

    def test_training_and_inference_commands_preserve_the_sampler_contract(self):
        code, output, error = self.invoke("smoke")
        self.assertEqual(code, 0, error)
        self.assertIn("--nproc_per_node=4", output)
        self.assertIn("dmd2_t2v_fa3.yaml", output)
        self.assertIn(str(self.root / "runs/day1-smoke/runtime/train.json"), output)
        training = json.loads((self.root / "configs/train/day1_smoke.json").read_text())
        inference = json.loads((self.root / "configs/infer/day1_student.json").read_text())
        self.assertEqual(training["training"]["distributed"]["hsdp_shard_dim"], 4)
        self.assertEqual(training["training"]["data"]["num_latent_t"], 20)
        self.assertEqual(training["method"]["dmd_denoising_steps"], [1000, 750, 500, 250])
        self.assertFalse(training["training"]["model"]["enable_torch_compile"])
        self.assertEqual(inference["generator"]["pipeline"]["components"]["override_pipeline_cls_name"], "WanDMDPipeline")
        self.assertEqual(inference["generator"]["pipeline"]["experimental"]["dmd_denoising_steps"], [1000, 750, 500, 250])
        self.assertEqual(inference["request"]["sampling"]["guidance_scale"], 1.0)
        self.assertEqual(inference["request"]["sampling"]["num_frames"], 77)

    def test_external_environment_output_paths_are_refused_even_in_dry_run(self):
        outside = str(Path(self.temp.name) / "outside")
        for key in ("UF_TEXT_DATA", "UF_RUN_DIR", "UF_EXPORT_DIR"):
            with self.subTest(key=key), patch.dict(os.environ, {key: outside}):
                code, _, error = self.invoke("preprocess")
                self.assertEqual(code, 1)
                self.assertIn("inside PROJECT_ROOT", error)
        code, _, error = self.invoke("infer", "--output", outside)
        self.assertEqual(code, 1)
        self.assertIn("inside PROJECT_ROOT", error)
        self.assertFalse(Path(outside).exists())

    def test_existing_symlink_cannot_escape_the_project(self):
        outside = Path(self.temp.name) / "outside"
        outside.mkdir()
        (self.root / "escape").symlink_to(outside, target_is_directory=True)
        with patch.dict(os.environ, {"UF_TEXT_DATA": str(self.root / "escape/text")}):
            code, _, error = self.invoke("preprocess")
        self.assertEqual(code, 1)
        self.assertIn("inside PROJECT_ROOT", error)
        self.assertEqual(list(outside.iterdir()), [])

    def test_upstream_override_is_confined_to_the_expected_checkout(self):
        with patch.dict(os.environ, {"UF_FASTVIDEO_DIR": str(self.root / "other-checkout")}):
            code, _, error = self.invoke("preprocess")
        self.assertEqual(code, 1)
        self.assertIn("PROJECT_ROOT/third_party/FastVideo", error)

    def test_resume_command_uses_the_supported_dotted_override_and_total_target(self):
        before = self.snapshot()
        code, output, error = self.invoke("smoke", "--resume-from", "runs/day1-smoke/checkpoint-20", "--steps", "40")
        self.assertEqual(code, 0, error)
        self.assertIn("--training.checkpoint.resume_from_checkpoint", output)
        self.assertIn(str(self.root / "runs/day1-smoke/checkpoint-20"), output)
        self.assertIn("train-resume20-to40.json", output)
        self.assertIn("total target=40", output)
        self.assertNotIn("--resume-from-checkpoint ", output)
        self.assertEqual(self.snapshot(), before)
        self.assertFalse((self.root / "runs").exists())
        code, _, error = self.invoke("smoke", "--resume-from", "runs/day1-smoke/checkpoint-20", "--steps", "20")
        self.assertEqual(code, 1)
        self.assertIn("must exceed", error)

    def test_incomplete_resume_checkpoint_is_refused_before_any_dependency_runs(self):
        checkpoint = self.root / "runs/day1-smoke/checkpoint-20"
        checkpoint.mkdir(parents=True)
        before = self.snapshot()
        code, output, error = self.invoke("smoke", "--resume-from", str(checkpoint), "--steps", "40", "--execute")
        self.assertEqual(code, 1)
        self.assertIn("Incomplete four-rank DCP checkpoint", error)
        self.assertNotIn("[run]", output)
        self.assertEqual(self.snapshot(), before)

    def test_partial_unfinished_or_malformed_teacher_receipts_stop_before_gpu(self):
        model = self.prepare_model()
        receipt = model / ".ultrafast-wan-assets.json"
        cases = [
            {"status": "partial_downloaded_verified", "partial": True, "full_asset_hashes_verified": False},
            {"status": "downloading"}, {"status": "failed"},
            {"partial": True}, {"partial": "true"}, {"partial": None},
            {"configs_only": True}, {"scope": "configs-tokenizer-only"}, {"schema_version": 2},
            {"full_asset_hashes_verified": False}, {"full_asset_hashes_verified": 1},
            "{", "[]",
        ]
        for change in cases:
            with self.subTest(change=change):
                value = json.dumps({**self.complete_receipt(), **change}) if isinstance(change, dict) else change
                receipt.write_text(value)
                with self.mocked_verification() as (ctx, gpu):
                    before = self.snapshot()
                    with self.assertRaisesRegex(RuntimeError, "[Tt]eacher asset receipt"):
                        ctx.verify(model=model)
                    gpu.assert_not_called()
                    self.assertEqual(self.snapshot(), before)

    def test_complete_matching_teacher_receipt_allows_the_existing_gpu_gate(self):
        model = self.prepare_model()
        (model / ".ultrafast-wan-assets.json").write_text(json.dumps(self.complete_receipt()))
        # Exact small fixture sizes are checked; weight contents are not read.
        read_bytes = Path.read_bytes

        def guarded(path, *args, **kwargs):
            if path.suffix == ".safetensors":
                raise AssertionError("Day 1 rehashed teacher weights")
            return read_bytes(path, *args, **kwargs)

        with self.mocked_verification() as (ctx, gpu):
            before = self.snapshot()
            with patch.object(Path, "read_bytes", guarded):
                ctx.verify(model=model)
            gpu.assert_called_once()
            self.assertEqual(self.snapshot(), before)

    def test_teacher_receipt_must_match_the_pinned_repo_revision_and_manifest(self):
        model = self.prepare_model()
        for key, value in (("repo", "other/model"), ("revision", "f" * 40), ("manifest_sha256", "0" * 64)):
            with self.subTest(key=key):
                receipt = {**self.complete_receipt(), key: value}
                (model / ".ultrafast-wan-assets.json").write_text(json.dumps(receipt))
                with self.mocked_verification() as (ctx, gpu):
                    with self.assertRaisesRegex(RuntimeError, "receipt identity"):
                        ctx.verify(model=model)
                    gpu.assert_not_called()

    def test_complete_manual_teacher_and_exported_student_have_distinct_asset_gates(self):
        teacher = self.prepare_model()
        with self.mocked_verification() as (ctx, gpu):
            ctx.verify(model=teacher)
            gpu.assert_called_once()
        exported = self.prepare_model("artifacts/models/exported-student")
        # An export can inherit this file when components are copied. It is
        # neither a teacher receipt to validate nor proof of student training.
        (exported / ".ultrafast-wan-assets.json").write_text("{copied partial teacher receipt")
        (self.root / "configs/wan_teacher_assets.json").unlink()
        with self.mocked_verification() as (ctx, gpu):
            ctx.verify(model=exported)
            gpu.assert_called_once()

    def test_missing_receipt_or_copied_complete_receipt_cannot_hide_missing_weights(self):
        model = self.prepare_model(complete=False)
        receipt = model / ".ultrafast-wan-assets.json"
        for copied_receipt in (False, True):
            if copied_receipt:
                receipt.write_text(json.dumps(self.complete_receipt()))
            with self.subTest(copied_receipt=copied_receipt), self.mocked_verification() as (ctx, gpu):
                before = self.snapshot()
                with self.assertRaisesRegex(RuntimeError, "Teacher asset file is missing"):
                    ctx.verify(model=model)
                gpu.assert_not_called()
                self.assertEqual(self.snapshot(), before)

    def test_teacher_files_must_have_exact_sizes_and_safe_regular_paths(self):
        model = self.prepare_model()
        weight = next(model.glob("transformer/*.safetensors"))
        content = weight.read_bytes()
        outside = Path(self.temp.name) / "outside-weight"
        outside.write_bytes(content)
        for change in ("truncated", "symlink", "directory"):
            with self.subTest(change=change):
                weight.unlink()
                if change == "truncated":
                    weight.write_bytes(content[:-1])
                elif change == "symlink":
                    weight.symlink_to(outside)
                else:
                    weight.mkdir()
                with self.mocked_verification() as (ctx, gpu):
                    with self.assertRaisesRegex(RuntimeError, "Teacher asset (file|path)"):
                        ctx.verify(model=model)
                    gpu.assert_not_called()
                if weight.is_dir():
                    weight.rmdir()
                else:
                    weight.unlink()
                weight.write_bytes(content)

    def test_teacher_receipt_requires_exact_verified_file_set_and_metadata(self):
        model = self.prepare_model()
        for change in ("missing", "empty", "duplicate", "extra", "size", "algorithm", "digest"):
            receipt = self.complete_receipt()
            records = receipt["verified_files"]
            if change == "missing":
                del receipt["verified_files"]
            elif change == "empty":
                receipt["verified_files"] = []
            elif change == "duplicate":
                records[-1] = dict(records[0])
            elif change == "extra":
                records[-1]["path"] = "unlisted.bin"
            elif change == "size":
                records[0]["size"] += 1
            elif change == "algorithm":
                records[0]["algorithm"] = "sha256"
            elif change == "digest":
                records[0]["digest"] = "0" * len(records[0]["digest"])
            (model / ".ultrafast-wan-assets.json").write_text(json.dumps(receipt))
            with self.subTest(change=change), self.mocked_verification() as (ctx, gpu):
                with self.assertRaisesRegex(RuntimeError, "Teacher asset receipt"):
                    ctx.verify(model=model)
                gpu.assert_not_called()

    def test_teacher_manifest_cannot_escape_the_model_directory(self):
        model = self.prepare_model()
        manifest_path = self.root / "configs/wan_teacher_assets.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["files"][0]["path"] = "../outside-model.json"
        manifest_path.write_text(json.dumps(manifest))
        with self.mocked_verification() as (ctx, gpu):
            with self.assertRaisesRegex(RuntimeError, "unsafe or duplicate"):
                ctx.verify(model=model)
            gpu.assert_not_called()

    def test_dry_run_does_not_read_or_change_existing_teacher_assets(self):
        model = self.prepare_model()
        (model / ".ultrafast-wan-assets.json").write_text("{invalid receipt")
        before = self.snapshot()
        read_text, read_bytes = Path.read_text, Path.read_bytes

        def guarded(reader):
            def read(path, *args, **kwargs):
                if path == model or model in path.parents:
                    raise AssertionError("Dry-run read model assets")
                return reader(path, *args, **kwargs)
            return read

        with patch.object(Path, "read_text", guarded(read_text)), patch.object(Path, "read_bytes", guarded(read_bytes)), \
                patch.object(day1.subprocess, "check_output") as git, patch.object(day1.subprocess, "Popen") as gpu, \
                patch.object(day1.subprocess, "run") as run:
            for command in ("preprocess", "smoke", "export", "infer"):
                with self.subTest(command=command):
                    code, _, error = self.invoke(command)
                    self.assertEqual(code, 0, error)
            git.assert_not_called()
            gpu.assert_not_called()
            run.assert_not_called()
        self.assertEqual(self.snapshot(), before)


if __name__ == "__main__":
    unittest.main()
