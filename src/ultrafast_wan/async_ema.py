# SPDX-License-Identifier: Apache-2.0
"""Experimental CPU EMA overlap; all consumers drain the pending update."""
from concurrent.futures import ThreadPoolExecutor

import torch
from fastvideo.train.callbacks.ema import EMACallback
from fastvideo.training.training_utils import EMA_FSDP, canonical_param_name

from ultrafast_wan.pinned_ema import PinnedEMA


class AsyncEMA(PinnedEMA):
    @classmethod
    def from_existing(cls, ema):
        obj = super().from_existing(ema)
        obj._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="wan-ema")
        obj._pending = None
        obj.async_updates = 0
        return obj

    def flush(self):
        pending = getattr(self, '_pending', None)
        if pending is not None:
            pending.result()  # Propagate worker errors; never silently drop EMA.
            self._pending = None

    def close(self):
        try:
            self.flush()
        finally:
            self._executor.shutdown(wait=True)

    @torch.no_grad()
    def update(self, module):
        self.flush()  # A single staging set must not be overwritten while in use.
        if self.live_verification_passed is not True or self.mode != 'local_shard' or self._disabled:
            return super().update(module)
        values = [(canonical_param_name(n), self._to_local_tensor(p.detach()))
                  for n, p in module.named_parameters() if p.requires_grad]
        devices = {v.device for _, v in values}
        if len(devices) != 1 or any(not v.is_cuda or v.dtype != torch.float32 for _, v in values):
            return super().update(module)
        self._staging = {n: self._staging[n] for n, _ in values if n in self._staging}
        for name, value in values:
            staging = self._staging.get(name)
            if staging is None or staging.shape != value.shape:
                staging = torch.empty_like(value, device='cpu', pin_memory=True)
                self._staging[name] = staging
            # Queue the snapshot on the training stream BEFORE it can enqueue
            # another optimizer update. The worker never touches live weights.
            staging.copy_(value, non_blocking=True)
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(next(iter(devices))))
        self._pending = self._executor.submit(self._finish_cpu, event, [n for n, _ in values])

    @torch.no_grad()
    def _finish_cpu(self, event, names):
        event.synchronize()
        for name in names:
            value = self._staging[name]
            if name not in self.shadow:
                self.shadow[name] = value.clone()
            else:
                self.shadow[name].mul_(self.decay).add_(value, alpha=1.0-self.decay)
        self.fast_updates += 1
        self.async_updates += 1

    def _init_shadow(self, module):
        self.flush()
        return EMA_FSDP._init_shadow(self, module)

    def state_dict(self):
        self.flush()
        return EMA_FSDP.state_dict(self)

    def load_state_dict(self, state):
        self.flush()
        return EMA_FSDP.load_state_dict(self, state)

    def copy_to_unwrapped(self, module):
        self.flush()
        return EMA_FSDP.copy_to_unwrapped(self, module)

    def apply_to_model(self, module):
        self.flush()
        return EMA_FSDP.apply_to_model(self, module)


class AsyncEMACallback(EMACallback):
    def on_train_start(self, method, iteration=0):
        super().on_train_start(method, iteration=iteration)
        self.student_ema = AsyncEMA.from_existing(self.student_ema)

    def on_train_end(self, method, iteration=0):
        if self.student_ema is not None:
            self.student_ema.close()
