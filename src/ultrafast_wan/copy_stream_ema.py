# SPDX-License-Identifier: Apache-2.0
"""Overlap EMA D2H copies as well as CPU arithmetic with the next forward.

Use the callback in training. Direct class callers must wait_for_snapshot()
on the mutation stream before updating weights; state/validation consumers
already flush. The optimizer dependency is a GPU stream wait, not a CPU sync.
"""
import torch
from fastvideo.train.callbacks.ema import EMACallback
from fastvideo.training.training_utils import canonical_param_name

from ultrafast_wan.async_ema import AsyncEMA, AsyncEMACallback


class CopyStreamEMA(AsyncEMA):
    @classmethod
    def from_existing(cls, ema):
        obj = super().from_existing(ema)
        obj._copy_stream = None
        obj._copy_event = None
        obj.copy_stream_enqueues = 0
        return obj

    def wait_for_snapshot(self):
        if self._copy_event is not None:
            torch.cuda.current_stream(self._copy_stream.device).wait_event(self._copy_event)

    @torch.no_grad()
    def update(self, module):
        self.flush()
        if self.live_verification_passed is not True or self.mode != 'local_shard' or self._disabled:
            return super().update(module)
        values = [(canonical_param_name(n), self._to_local_tensor(p.detach()))
                  for n,p in module.named_parameters() if p.requires_grad]
        devices = {v.device for _,v in values}
        if len(devices) != 1 or any(not v.is_cuda or v.dtype != torch.float32 for _,v in values):
            return super().update(module)
        device = next(iter(devices))
        if self._copy_stream is None or self._copy_stream.device != device:
            self._copy_stream = torch.cuda.Stream(device=device)
        self._staging = {n:self._staging[n] for n,_ in values if n in self._staging}
        # Snapshot only after the current optimizer; the callback waits for it
        # BEFORE the next optimizer. Later forwards are read-only on weights.
        self._copy_stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(self._copy_stream):
            for name, value in values:
                staging = self._staging.get(name)
                if staging is None or staging.shape != value.shape:
                    staging = torch.empty_like(value, device='cpu', pin_memory=True)
                    self._staging[name] = staging
                staging.copy_(value, non_blocking=True)
                value.record_stream(self._copy_stream)
            event = torch.cuda.Event()
            event.record(self._copy_stream)
        self._copy_event = event
        self.copy_stream_enqueues += 1
        self._pending = self._executor.submit(self._finish_cpu, event, [n for n,_ in values])


class CopyStreamEMACallback(AsyncEMACallback):
    def on_train_start(self, method, iteration=0):
        if type(method).__module__ != 'fastvideo.train.methods.distribution_matching.dmd2':
            raise ValueError('Copy-stream EMA requires the pinned unmanaged-optimizer DMD2 method')
        EMACallback.on_train_start(self, method, iteration=iteration)
        self.student_ema = CopyStreamEMA.from_existing(self.student_ema)

    def on_before_optimizer_step(self, method, iteration=0):
        self.student_ema.wait_for_snapshot()

    def on_training_step_end(self, method, loss_dict, iteration=0):
        super().on_training_step_end(method, loss_dict, iteration=iteration)
        tracker = getattr(method, 'tracker', None)
        if tracker is not None:
            tracker.log({'ema/copy_stream_enqueues': self.student_ema.copy_stream_enqueues}, iteration)
