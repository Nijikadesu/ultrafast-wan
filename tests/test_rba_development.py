"""Dependency-free execution boundaries for the RBA development entry points."""
import subprocess
import sys
import tempfile
import unittest
import importlib.util
from unittest.mock import patch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class RbaDevelopmentTests(unittest.TestCase):
    def invoke(self, script, args):
        return subprocess.run([sys.executable, str(ROOT/'rba/training'/script), *args],
                              capture_output=True, text=True, cwd=ROOT)

    def test_plan_needs_no_assets_or_gpu_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'absent'
            for mode in ('profile', 'screen'):
                result = self.invoke('bench.py', ['--config', '/missing/config', '--output', str(out), '--mode', mode])
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertFalse(out.exists())

    def test_execute_cannot_overwrite_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp)/'keep'
            marker.write_text('original')
            result = self.invoke('bench.py', ['--config', '/missing/config', '--output', tmp, '--execute'])
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(marker.read_text(), 'original')
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), ['keep'])

    def test_profile_must_cover_student_update_phase(self):
        result = self.invoke('bench.py', ['--config', '/missing/config', '--output', '/missing/output', '--steps', '1'])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('both DMD phases', result.stderr)

    def test_component_check_is_dry_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'absent'
            result = self.invoke('check_ema.py', ['--model', '/missing/model', '--output', str(out)])
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(out.exists())

    def test_loop_plan_is_dependency_free_for_all_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'absent'
            for mode in ('profile', 'numeric', 'screen'):
                result = self.invoke('loop_bench.py', ['--config', '/missing/config',
                                     '--output', str(out), '--mode', mode])
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertFalse(out.exists())
            result = self.invoke('loop_check_ema.py', ['--model', '/missing/model', '--output', str(out)])
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(out.exists())

    def test_loop_windows_must_cover_complete_dmd_cycles(self):
        result = self.invoke('loop_bench.py', ['--config', '/missing/config',
                             '--output', '/missing/output', '--mode', 'screen', '--window', '3'])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('complete five-step DMD cycles', result.stderr)

    def test_measure_plan_and_existing_output_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'absent'
            args = ['--baseline', '/missing/base', '--candidate', '/missing/candidate', '--output', str(out)]
            result = self.invoke('loop_measure.py', args)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(out.exists())
            out.mkdir()
            marker = out/'keep'
            marker.write_text('original')
            result = self.invoke('loop_measure.py', [*args, '--execute'])
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Output exists', result.stderr)
            self.assertEqual(marker.read_text(), 'original')

    def test_measure_receipt_keeps_previous_version_on_disk_error(self):
        spec = importlib.util.spec_from_file_location('loop_measure', ROOT/'rba/training/loop_measure.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp)/'processes.json'
            receipt.write_text('{"previous": true}\n')
            with patch.object(module.os, 'fsync', side_effect=OSError(28, 'No space left on device')):
                with self.assertRaises(OSError):
                    module.write(receipt, {'new': True})
            self.assertEqual(receipt.read_text(), '{"previous": true}\n')
            self.assertEqual(list(Path(tmp).iterdir()), [receipt])


if __name__ == '__main__':
    unittest.main()
