"""Offline source provenance checks using tiny real Git repositories."""
from copy import deepcopy
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from ultrafast_wan.source_checks import SourceCheckError, apply_locked_patches, verify_source


class SourceCheckTests(unittest.TestCase):
    def setUp(self):
        if shutil.which("git") is None:
            self.skipTest("Git is required for the offline source fixtures")
        temporary = tempfile.TemporaryDirectory(prefix="ultrafast-wan-source-")
        self.addCleanup(temporary.cleanup)
        self.workspace = Path(temporary.name).resolve()
        self.project = self.workspace / "project"
        self.checkout = self.project / "third_party" / "FastVideo"
        self.checkout.mkdir(parents=True)
        # Older Git versions on shared filesystems may not honor modern config env
        # overlays. Trust exact fixture paths in a temporary XDG config only.
        xdg = self.workspace / ".git-test-xdg"
        (xdg / "git").mkdir(parents=True)
        existing = PROJECT / "configs" / "local-git" / "git" / "config"

        def quote(value):
            return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"') + '"'

        config = []
        if existing.is_file():
            config.extend(["[include]", "\tpath = " + quote(existing)])
        config.extend(["[safe]", "\tdirectory = " + quote(self.checkout)])
        (xdg / "git" / "config").write_text("\n".join(config) + "\n")
        environment = patch.dict("os.environ", {"UF_GIT_CONFIG_HOME": str(xdg), "XDG_CONFIG_HOME": str(xdg)})
        environment.start()
        self.addCleanup(environment.stop)
        self.git("init", "--quiet")
        self.origin = "https://github.com/hao-ai-lab/FastVideo.git"
        self.git("remote", "add", "origin", self.origin)
        self.original = b"# Tiny source fixture\nvalue = 1\n"
        self.modified = b"# Tiny source fixture\nvalue = 2\n"
        (self.checkout / "fixture.py").write_bytes(self.original)
        (self.checkout / "other.py").write_text("other = 1\n")
        self.git("add", "fixture.py", "other.py")
        self.git("-c", "user.name=Source Fixture", "-c", "user.email=source@example.invalid",
                 "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null",
                 "commit", "--quiet", "-m", "tiny pinned source")
        self.commit = self.git("rev-parse", "HEAD").strip()
        self.repo = {"name": "FastVideo", "url": self.origin, "commit": self.commit, "patches": []}

    def git(self, *arguments, binary=False):
        result = subprocess.run(["git", "-C", str(self.checkout), *arguments], check=True,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=not binary)
        return result.stdout

    def declared_patch(self):
        source = self.checkout / "fixture.py"
        source.write_bytes(self.modified)
        content = self.git("diff", "--binary", "--full-index", "--no-ext-diff", "HEAD", binary=True)
        source.write_bytes(self.original)
        path = self.project / "patches" / "fixture.patch"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        repo = deepcopy(self.repo)
        repo["patches"] = [{"path": "patches/fixture.patch", "sha256": hashlib.sha256(content).hexdigest(),
                            "purpose": "Tiny offline compatibility patch"}]
        return repo, path, content

    def file_snapshot(self):
        return {str(path.relative_to(self.project)): path.read_bytes() for path in self.project.rglob("*")
                if path.is_file() and ".git" not in path.relative_to(self.project).parts}

    def test_clean_checkout_without_patches_keeps_original_contract(self):
        result = verify_source(self.project, self.checkout, self.repo)
        self.assertEqual(result["commit"], self.commit)
        self.assertEqual(result["declared_patches"], [])
        self.assertEqual(result["applied_patches"], [])
        (self.checkout / "other.py").write_text("other = 2\n")
        with self.assertRaises(SourceCheckError):
            verify_source(self.project, self.checkout, self.repo)

    def test_required_patch_missing_is_not_a_verified_checkout(self):
        repo, _, _ = self.declared_patch()
        before = self.file_snapshot()
        with self.assertRaises(SourceCheckError):
            verify_source(self.project, self.checkout, repo)
        result = verify_source(self.project, self.checkout, repo, require_patches=False)
        self.assertEqual(result["declared_patches"][0]["sha256"], repo["patches"][0]["sha256"])
        self.assertEqual(result["applied_patches"], [])
        self.assertEqual(self.file_snapshot(), before)

    def test_exact_canonical_patch_is_verified_without_changing_head(self):
        repo, path, expected = self.declared_patch()
        self.git("apply", str(path))
        result = verify_source(self.project, self.checkout, repo)
        self.assertEqual(result["commit"], self.commit)
        self.assertEqual(result["applied_patches"][0]["path"], "patches/fixture.patch")
        self.assertEqual(result["applied_patches"][0]["sha256"], repo["patches"][0]["sha256"])
        self.assertEqual(self.git("diff", "--binary", "--full-index", "--no-ext-diff", "HEAD", binary=True), expected)
        self.assertEqual(self.git("rev-parse", "HEAD").strip(), self.commit)

    def test_extra_tracked_change_or_untracked_file_cannot_hide_behind_patch(self):
        repo, path, _ = self.declared_patch()
        self.git("apply", str(path))
        other = self.checkout / "other.py"
        other.write_text("other = 2\n")
        with self.assertRaises(SourceCheckError):
            verify_source(self.project, self.checkout, repo)
        other.write_text("other = 1\n")
        (self.checkout / "untracked.txt").write_text("unexpected\n")
        with self.assertRaises(SourceCheckError):
            verify_source(self.project, self.checkout, repo)

    def test_patch_sha_and_unsafe_patch_paths_are_rejected_before_application(self):
        repo, path, content = self.declared_patch()
        path.write_bytes(content + b"\n")
        with self.assertRaises(SourceCheckError):
            apply_locked_patches(self.project, self.checkout, repo, execute=True)
        self.assertEqual((self.checkout / "fixture.py").read_bytes(), self.original)
        path.write_bytes(content)
        outside = self.workspace / "outside.patch"
        outside.write_bytes(content)
        for unsafe in ("../outside.patch", str(outside)):
            invalid = deepcopy(repo)
            invalid["patches"][0]["path"] = unsafe
            with self.subTest(path=unsafe), self.assertRaises(SourceCheckError):
                verify_source(self.project, self.checkout, invalid, require_patches=False)
        linked = path.parent / "linked.patch"
        linked.symlink_to(outside)
        invalid = deepcopy(repo)
        invalid["patches"][0]["path"] = "patches/linked.patch"
        with self.assertRaises(SourceCheckError):
            verify_source(self.project, self.checkout, invalid, require_patches=False)
        self.assertEqual((self.checkout / "fixture.py").read_bytes(), self.original)

    def test_patch_application_is_explicit_and_idempotent(self):
        repo, _, expected = self.declared_patch()
        before = self.file_snapshot()
        apply_locked_patches(self.project, self.checkout, repo)
        self.assertEqual(self.file_snapshot(), before)
        self.assertEqual(self.git("status", "--porcelain").strip(), "")
        apply_locked_patches(self.project, self.checkout, repo, execute=True)
        self.assertEqual((self.checkout / "fixture.py").read_bytes(), self.modified)
        first = self.file_snapshot()
        apply_locked_patches(self.project, self.checkout, repo, execute=True)
        self.assertEqual(self.file_snapshot(), first)
        self.assertEqual(self.git("diff", "--binary", "--full-index", "--no-ext-diff", "HEAD", binary=True), expected)
        self.assertEqual(self.git("rev-parse", "HEAD").strip(), self.commit)

    def test_checkout_symlink_cannot_redirect_patch_application_outside_its_slot(self):
        repo, _, _ = self.declared_patch()
        moved = self.workspace / "moved-checkout"
        self.checkout.rename(moved)
        self.checkout.symlink_to(moved, target_is_directory=True)
        with self.assertRaises(SourceCheckError):
            apply_locked_patches(self.project, self.checkout, repo, execute=True)
        self.assertEqual((moved / "fixture.py").read_bytes(), self.original)


if __name__ == "__main__":
    unittest.main()
