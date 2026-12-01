import importlib.util
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("upstreams", ROOT / "tools/upstreams.py")
upstreams = importlib.util.module_from_spec(spec)
spec.loader.exec_module(upstreams)


class UpstreamTests(unittest.TestCase):
    def test_all_sources_are_immutable(self):
        repos = upstreams.load_lock()
        self.assertGreaterEqual(len(repos), 2)
        self.assertTrue(all(len(r["commit"]) == 40 for r in repos))

    def test_dry_run_does_not_create_or_fetch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo = {**upstreams.load_lock()[0], "patches": []}
            with mock.patch.object(upstreams.subprocess, "run") as run:
                upstreams.fetch(repo, False, root)
                run.assert_not_called()
            self.assertEqual(list(root.iterdir()), [])

    def test_existing_noncheckout_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo = {**upstreams.load_lock()[0], "patches": []}
            dest = root / "third_party" / repo["name"]
            dest.mkdir(parents=True)
            (dest / "keep.txt").write_text("keep", encoding="utf-8")
            with self.assertRaises(ValueError):
                upstreams.fetch(repo, True, root)
            self.assertEqual((dest / "keep.txt").read_text(), "keep")

    def test_symlink_destination_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "third_party").mkdir()
            (root / "outside").mkdir()
            (root / "third_party" / "FastVideo").symlink_to(root / "outside", target_is_directory=True)
            with self.assertRaises(ValueError):
                upstreams.destination(root, "FastVideo")

    def test_fetch_accepts_a_verified_base_that_still_needs_declared_patches(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo = upstreams.load_lock()[0]
            for states in (["missing", "patch-missing"], ["patch-missing"]):
                output = io.StringIO()
                with self.subTest(states=states), mock.patch.object(upstreams, "inspect", side_effect=states):
                    with mock.patch.object(upstreams.subprocess, "run") as run, redirect_stdout(output):
                        upstreams.fetch(repo, execute=True, root=root)
                self.assertIn("apply_source_patches.py", output.getvalue())
                self.assertEqual(run.call_count, 4 if states[0] == "missing" else 0)
                self.assertEqual(list(root.iterdir()), [])

    def test_third_party_symlink_is_rejected_before_fetch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            outside = root / "outside"
            outside.mkdir()
            (root / "third_party").symlink_to(outside, target_is_directory=True)
            repo = {**upstreams.load_lock()[0], "patches": []}
            with mock.patch.object(upstreams.subprocess, "run") as run:
                with self.assertRaises(ValueError):
                    upstreams.fetch(repo, execute=True, root=root)
            run.assert_not_called()
            self.assertEqual(list(outside.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
