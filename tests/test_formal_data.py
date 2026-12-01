"""Meaningful CPU checks for deterministic selection and leakage primitives."""
import importlib.util
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("prepare_formal_data", ROOT / "tools/prepare_formal_data.py")
DATA = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DATA)
PREP_SPEC = importlib.util.spec_from_file_location("preprocess_formal_text", ROOT / "tools/preprocess_formal_text.py")
PREP = importlib.util.module_from_spec(PREP_SPEC)
PREP_SPEC.loader.exec_module(PREP)


class FormalDataTests(unittest.TestCase):
    def test_symlink_escape_rejected_before_embedding_lock_write(self):
        with tempfile.TemporaryDirectory() as directory:
            root = (Path(directory) / "project").resolve()
            outside = (Path(directory) / "outside").resolve()
            root.mkdir(); outside.mkdir()
            (root / "artifacts").symlink_to(outside, target_is_directory=True)
            with self.assertRaises(RuntimeError):
                PREP.checked_destinations(root, ["train"])
            self.assertEqual(list(outside.iterdir()), [])

    def test_different_teacher_cannot_claim_converted_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with self.assertRaises(RuntimeError):
                PREP.checked_model(root, "artifacts/models/unregistered-teacher")

    def test_existing_payload_does_not_bypass_missing_license_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            data = root / "artifacts/source.txt"
            data.parent.mkdir()
            data.write_text("verified text")
            source = {"local_path": "artifacts/source.txt", "size_bytes": data.stat().st_size,
                      "sha256": DATA.sha(data), "readme_url": "https://example.invalid/pinned/README.md"}
            with patch.object(DATA, "ROOT", root), patch.object(DATA.urllib.request, "urlopen", return_value=io.BytesIO(b"wrong license")):
                with self.assertRaises(RuntimeError):
                    DATA.fetch({"source": source})
            self.assertFalse((data.parent / "source-receipt.json").exists())
            with patch.object(DATA, "ROOT", root), patch.object(DATA.urllib.request, "urlopen", return_value=io.BytesIO(b"---\nlicense: cc-by-nc-sa-4.0\n---")):
                DATA.fetch({"source": source})
            self.assertTrue((data.parent / "source-receipt.json").is_file())

    def test_normalization_catches_case_spacing_and_unicode_duplicates(self):
        self.assertEqual(DATA.normalize("Ａ  CAT, walks!"), DATA.normalize("a cat walks"))

    def test_exact_lexical_near_duplicate_gate(self):
        words = "a young woman walks slowly along a quiet forest path with a red umbrella under gentle rain".split()
        index = DATA.NearIndex(0.8)
        index.add(DATA.shingles(words))
        self.assertTrue(index.duplicate(DATA.shingles(words + ["today"])))
        self.assertFalse(index.duplicate(DATA.shingles("a spacecraft travels past distant stars in a purple galaxy".split())))

    def test_opening_subject_weight(self):
        subject, _, _ = DATA.classify("a cat sits on a table in a room".split())
        self.assertEqual(subject, "animal")

    def test_default_commands_never_download_or_load_model(self):
        for command in ([sys.executable, "tools/prepare_formal_data.py", "fetch"],
                        ["bash", "scripts/preprocess_formal_text.sh"]):
            result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('"status": "planned"', result.stdout)


if __name__ == "__main__":
    unittest.main()
