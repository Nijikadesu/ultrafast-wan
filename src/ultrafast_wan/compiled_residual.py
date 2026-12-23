# SPDX-License-Identifier: Apache-2.0
"""Experimental no-grad Wan residual fusion with eager rounding boundaries."""
from contextlib import contextmanager
import random

import numpy as np
import torch

from fastvideo.logger import init_logger
from fastvideo.models.wan.transformer import WanTransformerBlock
from fastvideo.train.callbacks.callback import Callback

logger = init_logger(__name__)


@contextmanager
def _preserve_rng(device):
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[device]):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def _residual_stream(residual, update, gate):
    # Wan casts this result to the stream dtype immediately after the module.
    return (residual + update * gate).to(residual.dtype)


class CompiledResidualCallback(Callback):
    def on_train_start(self, method, iteration=0):
        if type(method).__module__ != 'fastvideo.train.methods.distribution_matching.dmd2':
            raise ValueError('Residual fusion is restricted to pinned dense Wan DMD2')
        with _preserve_rng(torch.cuda.current_device()):
            self._compiled = torch.compile(_residual_stream, fullgraph=True,
                options={'emulate_precision_casts': True, 'triton.cudagraphs': False})
        self.compiled_calls = 0
        self.grad_path_calls = 0
        self.fallback_calls = 0
        self._verified = set()
        self._disabled = False
        self._originals = []
        for role in ('student', 'teacher', 'critic'):
            for block in getattr(method, role).transformer.modules():
                if isinstance(block, WanTransformerBlock):
                    module = block.mlp_residual
                    original = module.forward
                    self._originals.append((module, original))
                    module.forward = self._wrap(original)
        if not self._originals:
            raise RuntimeError('No Wan residual modules found')
        logger.info('No-grad residual fusion configured for %d modules', len(self._originals))

    def _wrap(self, original):
        def forward(residual, update, gate):
            if torch.is_grad_enabled():
                self.grad_path_calls += 1
                return original(residual, update, gate)
            supported = (not self._disabled and isinstance(gate, torch.Tensor)
                and residual.is_cuda and update.is_cuda and gate.is_cuda
                and residual.dtype == update.dtype == torch.bfloat16
                and gate.dtype == torch.float32 and residual.ndim == update.ndim == gate.ndim == 3
                and residual.shape == update.shape and gate.shape[1] == 1
                and gate.shape[0] == residual.shape[0] and gate.shape[2] == residual.shape[2])
            if not supported:
                self.fallback_calls += 1
                return original(residual, update, gate)
            key = tuple((tuple(x.shape), x.stride(), x.dtype) for x in (residual, update, gate))
            try:
                if key not in self._verified:
                    with _preserve_rng(residual.device.index):
                        result = self._compiled(residual, update, gate)
                    reference = original(residual, update, gate).to(residual.dtype)
                    if not torch.equal(result, reference):
                        raise RuntimeError('First live residual comparison was not bitwise equal')
                    self._verified.add(key)
                    logger.info('Compiled residual first-live bitwise check passed')
                else:
                    result = self._compiled(residual, update, gate)
                self.compiled_calls += 1
                return result
            except Exception:
                self._disabled = True
                self.fallback_calls += 1
                logger.exception('Compiled residual disabled; reverting to upstream')
                return original(residual, update, gate)
        return forward

    def on_training_step_end(self, method, loss_dict, iteration=0):
        tracker = getattr(method, 'tracker', None)
        if tracker is not None:
            tracker.log({'residual_fusion/compiled_calls': self.compiled_calls,
                         'residual_fusion/grad_path_calls': self.grad_path_calls,
                         'residual_fusion/fallback_calls': self.fallback_calls}, iteration)

    def on_train_end(self, method, iteration=0):
        for module, original in self._originals:
            module.forward = original
        logger.info('Compiled residual calls=%d grad_path=%d fallbacks=%d',
                    self.compiled_calls, self.grad_path_calls, self.fallback_calls)
