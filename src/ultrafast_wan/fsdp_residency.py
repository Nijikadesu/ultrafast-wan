# SPDX-License-Identifier: Apache-2.0
"""Experimental within-iteration FSDP residency for dense DMD multi-forwards."""
from torch.distributed.fsdp import FSDPModule
from fastvideo.logger import init_logger
from fastvideo.train.callbacks.callback import Callback

logger = init_logger(__name__)


class IterationResidencyCallback(Callback):
    """Hold compute parameters across forwards, reshard before every optimizer.

    Place first in the callback dictionary, before gradient clipping and EMA.
    Validation caches must also be discarded after the EMA swap is restored.
    """
    def on_train_start(self, method, iteration=0):
        if next(iter(self._callback_dict._callbacks)) != self.name:
            raise ValueError('IterationResidencyCallback must precede other callbacks')
        if type(method).__module__ != 'fastvideo.train.methods.distribution_matching.dmd2':
            raise ValueError('This development candidate is restricted to the pinned DMD2 method')
        self.units = []
        for role in ('student', 'critic', 'teacher'):
            model = getattr(method, role).transformer
            if not isinstance(model, FSDPModule):
                raise ValueError('Expected the pinned FSDP2 Wan transformer')
            model.set_reshard_after_forward(False, recurse=True)
            self.units.extend(m for m in model.modules() if isinstance(m, FSDPModule))
        self.reshard_sweeps = 0
        logger.info('DMD iteration residency enabled for %d FSDP units', len(self.units))

    def _reshard(self):
        for unit in reversed(self.units):
            unit.reshard()
        self.reshard_sweeps += 1

    def on_before_optimizer_step(self, method, iteration=0):
        self._reshard()

    def on_validation_begin(self, method, iteration=0):
        self._reshard()

    def on_validation_end(self, method, iteration=0):
        self._reshard()

    def on_train_end(self, method, iteration=0):
        self._reshard()
        logger.info('DMD iteration residency completed %d reshard sweeps', self.reshard_sweeps)
