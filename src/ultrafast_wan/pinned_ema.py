# SPDX-License-Identifier: Apache-2.0
"""Experimental opt-in EMA transfer optimization for the pinned FastVideo engine.

Keep upstream CPU FP32 mul/add arithmetic and state layout. Only batch the
CUDA-to-CPU copies. Not enabled by the normal training configuration.
"""
from __future__ import annotations

import torch
from fastvideo.logger import init_logger
from fastvideo.train.callbacks.ema import EMACallback
from fastvideo.training.training_utils import EMA_FSDP, canonical_param_name

logger = init_logger(__name__)


class PinnedEMA(EMA_FSDP):
    """One pinned staging tensor per local FP32 CUDA shard; one stream wait."""

    @classmethod
    def from_existing(cls, ema: EMA_FSDP) -> PinnedEMA:
        obj = object.__new__(cls)
        obj.__dict__.update(ema.__dict__)
        obj._staging = {}
        obj.fast_updates = 0
        obj.fallback_updates = 0
        obj.live_verification_passed = None
        obj._disabled = False
        return obj

    @property
    def pinned_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self._staging.values())

    @torch.no_grad()
    def update(self, module):
        if self.mode != 'local_shard' or self._disabled:
            self.fallback_updates += 1
            return EMA_FSDP.update(self, module)
        values = [(canonical_param_name(name), self._to_local_tensor(p.detach()))
                  for name, p in module.named_parameters() if p.requires_grad]
        devices = {v.device for _, v in values}
        if (len(devices) != 1 or any(not v.is_cuda or v.dtype != torch.float32 for _, v in values)):
            self.fallback_updates += 1
            return EMA_FSDP.update(self, module)
        # First live update checks both the actual transfer and the actual EMA
        # result against the unmodified upstream method. Do not hide failure.
        reference = None
        if self.live_verification_passed is None:
            reference = object.__new__(EMA_FSDP)
            reference.__dict__.update(self.__dict__)
            reference.shadow = {k: v.clone() for k, v in self.shadow.items()}
            EMA_FSDP.update(reference, module)
        names = {name for name, _ in values}
        self._staging = {k: v for k, v in self._staging.items() if k in names}
        for name, local in values:
            staging = self._staging.get(name)
            if staging is None or staging.shape != local.shape:
                staging = torch.empty_like(local, device='cpu', pin_memory=True)
                self._staging[name] = staging
            staging.copy_(local, non_blocking=True)
        device = next(iter(devices))
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(device))
        event.synchronize()  # CPU must never read a staging buffer before D2H completes.
        for name, _ in values:
            v_cpu = self._staging[name]
            if name not in self.shadow:
                self.shadow[name] = v_cpu.clone()
            else:
                self.shadow[name].mul_(self.decay).add_(v_cpu, alpha=1.0-self.decay)
        if reference is not None:
            equal = self.shadow.keys() == reference.shadow.keys() and all(
                torch.equal(self.shadow[k], reference.shadow[k]) for k in self.shadow)
            self.live_verification_passed = equal
            if not equal:
                self.shadow = reference.shadow
                self._disabled = True
                self._staging.clear()
                self.fallback_updates += 1
                logger.warning('Pinned EMA failed first-update equality; restored upstream state and disabled fast path')
                return
            logger.info('Pinned EMA first-update bitwise verification passed (%d tensors)', len(values))
        self.fast_updates += 1


class PinnedEMACallback(EMACallback):
    """Use via explicit callbacks.ema._target_; preserves lifecycle/checkpoints."""

    def on_train_start(self, method, iteration=0):
        super().on_train_start(method, iteration=iteration)
        self.student_ema = PinnedEMA.from_existing(self.student_ema)
