"""CPU-only contracts for independent step ablations."""
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from ultrafast_wan import step_ablation as a


class StepAblationTests(unittest.TestCase):
    def test_only_intended_training_fields_change(self):
        base = json.loads((ROOT / 'configs/train/formal_dmd2.json').read_text())
        for n in (1, 2, 10):
            result = a.overlay_for(base, n, 4000)
            self.assertEqual(result['method']['dmd_denoising_steps'], a.SCHEDULES[n])
            self.assertEqual(result['callbacks']['validation']['sampling_timesteps'], a.SCHEDULES[n])
            self.assertEqual(result['training']['loop']['gradient_accumulation_steps'], 2)
            restored = copy.deepcopy(result)
            restored['method']['dmd_denoising_steps'] = base['method']['dmd_denoising_steps']
            restored['callbacks']['validation'] = base['callbacks']['validation']
            restored['training']['distributed'] = base['training']['distributed']
            restored['training']['loop'] = base['training']['loop']
            self.assertEqual(restored, base)

    def test_four_gpu_config_disables_implicit_wandb(self):
        base = json.loads((ROOT / 'configs/train/formal_dmd2.json').read_text())
        for n in (2, 10):
            cfg = a.overlay_for(base, n, 4000, 4)
            self.assertEqual(cfg['training']['distributed'], base['training']['distributed'])
            self.assertEqual(cfg['training']['loop'], base['training']['loop'])
            self.assertEqual(cfg['training']['tracker']['project_name'], base['training']['tracker']['project_name'])
            self.assertEqual(cfg['training']['tracker']['trackers'], ['none'])
            cfg['method'] = base['method']
            cfg['callbacks']['validation'] = base['callbacks']['validation']
            cfg['training']['tracker'] = base['training']['tracker']
            self.assertEqual(cfg, base)

    def test_four_rank_checkpoint_rejects_two_rank_state(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.fixture(Path(directory))
            with self.assertRaises(ValueError):
                a.checkpoint(path, 1, 4)
            for rank in (2, 3):
                (path / f'rng_state_rank{rank}.pt').write_bytes(b'synthetic')
            metadata = json.loads((path / 'metadata.json').read_text())
            metadata['config']['training']['distributed']['num_gpus'] = 4
            metadata['config']['training']['loop']['gradient_accumulation_steps'] = 1
            (path / 'metadata.json').write_text(json.dumps(metadata))
            self.assertEqual(a.checkpoint(path, 1, 4), 4000)
            with self.assertRaises(ValueError):
                a.checkpoint(path, 1, 2)

    def test_dry_run_has_no_output_or_gpu_work(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            run = Path(directory) / 'not-created'
            with contextlib.redirect_stdout(io.StringIO()):
                a.main(['--run-root', str(run)])
            self.assertFalse(run.exists())

    def test_export_plan_uses_the_training_output_root(self):
        tool = ROOT / "tools/export_ablation_student.py"
        for steps, run_root in [(1, "runs/step-ablation-v1"), (2, "runs/step-ablation-4gpu-v2"),
                                (10, "runs/step-ablation-4gpu-v2"), (2, "runs/custom")]:
            command = [sys.executable, "-S", str(tool), "--steps", str(steps)]
            if run_root == "runs/custom":
                command.extend(["--run-root", run_root])
            with self.subTest(steps=steps, root=run_root):
                output = subprocess.check_output(command, text=True, cwd=ROOT / "tools")
                self.assertIn(f"{run_root}/steps-{steps}/checkpoint-4000", output)

    def test_export_rejects_output_root_outside_checkout(self):
        command = [sys.executable, "-S", str(ROOT / "tools/export_ablation_student.py"),
                   "--steps", "2", "--run-root", str(ROOT.parent)]
        result = subprocess.run(command, text=True, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("inside the project", result.stderr)

    def fixture(self, root):
        path = root / 'checkpoint-4000'
        (path / 'dcp').mkdir(parents=True)
        for name in ['dcp/.metadata', 'dcp/test.distcp', 'rng_state_rank0.pt', 'rng_state_rank1.pt']:
            (path / name).write_bytes(b'synthetic')
        (path / '.complete').write_text('complete\n')
        metadata = {'step': 4000, 'config': {'method': {'dmd_denoising_steps': [1000]},
            'training': {'distributed': {'num_gpus': 2}, 'loop': {'gradient_accumulation_steps': 2}}}}
        (path / 'metadata.json').write_text(json.dumps(metadata))
        return path

    def test_two_rank_checkpoint_and_wrong_schedule(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.fixture(Path(directory))
            self.assertEqual(a.checkpoint(path, 1), 4000)
            with self.assertRaises(ValueError):
                a.checkpoint(path, 2)
            (path / 'rng_state_rank2.pt').write_bytes(b'synthetic')
            with self.assertRaises(ValueError):
                a.checkpoint(path, 1)

    def test_incomplete_checkpoint_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.fixture(Path(directory))
            (path / 'dcp/test.distcp').write_bytes(b'')
            with self.assertRaises(ValueError):
                a.checkpoint(path, 1)

    def test_invalid_queue_arguments(self):
        for args in (['--order', '1', '1'], ['--iterations', '0'], ['--max-hours', 'nan']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                a.main(args)


if __name__ == '__main__':
    unittest.main()
