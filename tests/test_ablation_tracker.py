"""Exercise actual upstream config normalization and tracker selection on CPU."""
import ast
import contextlib
import copy
import enum
import importlib.util
import json
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from ultrafast_wan.step_ablation import overlay_for
UPSTREAM = ROOT / 'third_party/FastVideo/fastvideo'


@unittest.skipUnless(sys.version_info >= (3, 10), 'Upstream requires Python 3.10+; also run with UF_PYTHON')
@unittest.skipUnless((UPSTREAM / 'train/utils/config.py').exists(), 'Requires locked upstream source')
class TrackerParsingTests(unittest.TestCase):
    def test_none_survives_real_config_normalization_and_finish(self):
        spec = importlib.util.spec_from_file_location('ablation_test_training_config', UPSTREAM / 'train/utils/training_config.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        self.addCleanup(sys.modules.pop, spec.name)
        spec.loader.exec_module(module)
        ns = dict(vars(module), contextlib=contextlib, Enum=enum.Enum, os=os)
        # Avoid FastVideo package initialization (CUDA discovery); retain the
        # complete, unchanged normalization function and its actual dataclasses.
        selections = [
            ('train/utils/config.py', None),
            ('training/trackers.py', {'BaseTracker', 'DummyTracker', 'Trackers', 'initialize_trackers'}),
            ('train/utils/tracking.py', {'build_tracker'}),
        ]
        for relative, names in selections:
            tree = ast.parse((UPSTREAM / relative).read_text())
            nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                     and (names is None or n.name in names)]
            tree = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), *nodes], type_ignores=[])
            exec(compile(ast.fix_missing_locations(tree), relative, 'exec'), ns)
        # Supply unchanged CPU helper definitions without importing CUDA packages.
        helpers = {}
        for relative, name in [
            ('dataset/sequence_capacity.py', 'validate_fixed_sequence_capacities'),
            ('train/utils/distributed_strategy.py', 'normalize_distributed_strategy'),
        ]:
            tree = ast.parse((UPSTREAM / relative).read_text())
            nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
            nodes += [n for n in tree.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == 'SUPPORTED_DISTRIBUTED_STRATEGIES' for t in n.targets)]
            helper = types.ModuleType('fastvideo.' + relative[:-3].replace('/', '.'))
            tree = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), *nodes], type_ignores=[])
            exec(compile(ast.fix_missing_locations(tree), relative, 'exec'), helper.__dict__)
            helpers[helper.__name__] = helper
        self.enterContext(patch.dict(sys.modules, helpers))
        ns['SUPPORTED_TRACKERS'] = {t.value for t in ns['Trackers']}
        ns['get_world_group'] = lambda: types.SimpleNamespace(rank=0)
        def unexpected_wandb(*args, **kwargs):
            raise AssertionError('W&B would initialize')
        ns['WandbTracker'] = unexpected_wandb
        base = json.loads((ROOT / 'configs/train/formal_dmd2.json').read_text())
        for steps in (2, 10):
            cfg = overlay_for(base, steps, 4000, 4)
            old = copy.deepcopy(cfg)
            old['training']['tracker'].update(project_name='', trackers=[])
            parsed_old = ns['_build_training_config'](old['training'], models=old.get('models', {}), pipeline_config=None)
            self.assertEqual(parsed_old.tracker.project_name, 'fastvideo')
            with self.assertRaisesRegex(AssertionError, 'W&B would initialize'):
                ns['build_tracker'](parsed_old.tracker, parsed_old.checkpoint, config=old)
            parsed = ns['_build_training_config'](cfg['training'], models=cfg.get('models', {}), pipeline_config=None)
            self.assertEqual(parsed.tracker.trackers, ['none'])
            tracker = ns['build_tracker'](parsed.tracker, parsed.checkpoint, config=cfg)
            self.assertIsInstance(tracker, ns['DummyTracker'])
            tracker.log({'loss': .25}, 4000)
            tracker.finish()
            tracker.finish()


if __name__ == '__main__':
    unittest.main()
