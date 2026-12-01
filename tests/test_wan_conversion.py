"""Offline conversion mapping and separate teacher-provenance gate contracts."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def module(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


conversion = module("conversion_tool", "tools/convert_wan_assets.py")
day1 = module("conversion_day1", "src/ultrafast_wan/day1.py")


class ConversionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.model = self.root / "converted"
        self.model.mkdir()
        (self.model / "weights").write_bytes(b"verified fixture")
        self.digest = hashlib.sha256(b"verified fixture").hexdigest()
        self.manifest = {"schema_version": 1, "repo": "Wan-AI/Wan2.1-T2V-1.3B", "revision": "a"*40,
                         "artifact_type": "native-to-diffusers-conversion", "conversion": {"source_lock_sha256": "b"*64},
                         "file_count": 1, "total_size_bytes": 16,
                         "files": [{"path": "weights", "size": 16, "sha256": self.digest}]}
        self.path = self.root / "manifest.json"
        self.path.write_text(json.dumps(self.manifest))
        self.receipt = {"schema_version": 1, "status": "converted_verified", "partial": False, "configs_only": False,
                        "scope": "complete-teacher-files", "full_asset_hashes_verified": True,
                        "repo": self.manifest["repo"], "revision": self.manifest["revision"],
                        "manifest_sha256": hashlib.sha256(self.path.read_bytes()).hexdigest(),
                        "conversion": self.manifest["conversion"],
                        "verified_files": [{"path": "weights", "size": 16, "algorithm": "sha256", "digest": self.digest}]}
        self.receipt_path = self.model / ".ultrafast-wan-assets.json"
        self.save_receipt()

    def save_receipt(self):
        self.receipt_path.write_text(json.dumps(self.receipt))

    def verify(self):
        day1.require_verified_teacher_receipt(self.model, self.path, converted=True)

    def test_complete_conversion_is_accepted_only_by_converted_gate(self):
        self.verify()
        with self.assertRaises(RuntimeError):
            day1.require_verified_teacher_receipt(self.model, self.path)

    def test_converted_gate_follows_locked_location_without_receipt_fallback(self):
        configs = self.root / "configs"
        configs.mkdir()
        standard = self.root / "artifacts/models/Wan2.1-T2V-1.3B-Diffusers"
        (configs / "models.lock.json").write_text(json.dumps({"models": [
            {"artifact_id": "native-conversion-v1", "local_path": str(standard.relative_to(self.root))}]}))
        self.assertTrue(day1.is_converted_teacher(self.root, standard))
        self.assertFalse(day1.is_converted_teacher(self.root, self.model))
        with self.assertRaises(RuntimeError):
            day1.require_verified_teacher_receipt(standard, self.path, converted=True)

    def test_conversion_requires_receipt_and_matching_provenance(self):
        self.receipt_path.unlink()
        with self.assertRaises(RuntimeError):
            self.verify()
        self.receipt["conversion"] = {"source_lock_sha256": "c"*64}
        self.save_receipt()
        with self.assertRaises(RuntimeError):
            self.verify()

    def test_partial_downloaded_or_forged_metadata_cannot_pass(self):
        for key, value in [("status", "downloaded_verified"), ("partial", True), ("manifest_sha256", "d"*64)]:
            original = self.receipt[key]
            self.receipt[key] = value
            self.save_receipt()
            with self.assertRaises(RuntimeError):
                self.verify()
            self.receipt[key] = original

    def test_missing_or_symlinked_weight_rejected(self):
        weight = self.model / "weights"
        weight.unlink()
        with self.assertRaises(RuntimeError):
            self.verify()
        target = self.root / "outside"
        target.write_bytes(b"verified fixture")
        weight.symlink_to(target)
        with self.assertRaises(RuntimeError):
            self.verify()

    def test_t5_gated_ffn_and_relative_bias_mapping(self):
        expected = {
            "blocks.23.ffn.gate.0.weight": "encoder.block.23.layer.1.DenseReluDense.wi_0.weight",
            "blocks.0.ffn.fc1.weight": "encoder.block.0.layer.1.DenseReluDense.wi_1.weight",
            "blocks.12.pos_embedding.embedding.weight": "encoder.block.12.layer.0.SelfAttention.relative_attention_bias.weight",
            "token_embedding.weight": "shared.weight", "norm.weight": "encoder.final_layer_norm.weight"}
        for key, value in expected.items():
            self.assertEqual(conversion.t5_key(key), value)
        for invalid in ("blocks.24.norm1.weight", "blocks.0.ffn.extra.weight", "decoder.weight"):
            with self.assertRaises(ValueError):
                conversion.t5_key(invalid)

    def test_default_conversion_plan_does_not_import_torch_or_write(self):
        import subprocess
        result = subprocess.run(["python3", str(ROOT / "tools/convert_wan_assets.py")], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("[plan]", result.stdout)


if __name__ == "__main__":
    unittest.main()
