# SPDX-License-Identifier: Apache-2.0
"""Experimental pinned-DMD snapshot reuse; retain every CPU EMA update."""
import torch
from fastvideo.train.callbacks.ema import EMACallback
from fastvideo.train.methods.distribution_matching.dmd2 import DMD2Method
from fastvideo.training.training_utils import canonical_param_name
from ultrafast_wan.async_ema import AsyncEMA, AsyncEMACallback

class _Ready:
    def synchronize(self):
        pass

class SnapshotReuseEMA(AsyncEMA):
    @classmethod
    def from_existing(cls, ema):
        obj=super().from_existing(ema)
        obj._snapshot_fingerprint=None
        obj._reuse_allowed=False
        obj.snapshot_copies=0
        obj.snapshot_reuses=0
        obj.snapshot_reuse_verified=False
        return obj

    def invalidate_snapshot(self):
        self._snapshot_fingerprint=None
        self._reuse_allowed=False

    @torch.no_grad()
    def update(self,module):
        self.flush()
        allowed=self._reuse_allowed
        self._reuse_allowed=False
        values=[];fingerprint=[]
        for name,p in module.named_parameters():
            if not p.requires_grad:
                continue
            name=canonical_param_name(name)
            local=self._to_local_tensor(p.detach())
            values.append((name,local))
            fingerprint.append((name,p._version,local._version,local.data_ptr(),tuple(local.shape),tuple(local.stride()),str(local.dtype),str(local.device)))
        fingerprint=tuple(fingerprint)
        supported=bool(values) and self.mode=='local_shard' and not self._disabled and all(v.is_cuda and v.dtype==torch.float32 for _,v in values)
        reuse=supported and allowed and self.live_verification_passed is True and fingerprint==self._snapshot_fingerprint
        if reuse:
            if not self.snapshot_reuse_verified:
                if not all(name in self._staging and torch.equal(self._staging[name],v.cpu()) for name,v in values):
                    raise RuntimeError('Unchanged-version student snapshot differs on first reuse')
                self.snapshot_reuse_verified=True
            self._pending=self._executor.submit(self._finish_cpu,_Ready(),[n for n,_ in values])
            self.snapshot_reuses+=1
            return
        super().update(module)
        if supported and self.live_verification_passed is True:
            self._snapshot_fingerprint=fingerprint
            self.snapshot_copies+=1
        else:
            self.invalidate_snapshot()

    def _init_shadow(self,module):
        self.invalidate_snapshot()
        return super()._init_shadow(module)

    def load_state_dict(self,state):
        self.invalidate_snapshot()
        return super().load_state_dict(state)

    def apply_to_model(self,module):
        self.invalidate_snapshot()
        return super().apply_to_model(module)

    def copy_to_unwrapped(self,module):
        self.invalidate_snapshot()
        return super().copy_to_unwrapped(module)

class SnapshotReuseEMACallback(AsyncEMACallback):
    def on_train_start(self,method,iteration=0):
        if type(method) is not DMD2Method:
            raise ValueError('Snapshot reuse is restricted to pinned DMD2Method')
        EMACallback.on_train_start(self,method,iteration=iteration)
        self.student_ema=SnapshotReuseEMA.from_existing(self.student_ema)

    def on_training_step_end(self,method,loss_dict,iteration=0):
        if self.student_ema is not None:
            self.student_ema._reuse_allowed=not method._should_update_student(iteration)
        super().on_training_step_end(method,loss_dict,iteration=iteration)
        if method.tracker is not None and self.student_ema is not None:
            ema=self.student_ema
            method.tracker.log({'ema/snapshot_copies':ema.snapshot_copies,'ema/snapshot_reuses':ema.snapshot_reuses,'ema/snapshot_reuse_verified':int(ema.snapshot_reuse_verified)},iteration)

    def on_train_end(self,method,iteration=0):
        super().on_train_end(method,iteration=iteration)
        if self.student_ema is not None and (self.student_ema.snapshot_reuses<=0 or not self.student_ema.snapshot_reuse_verified):
            raise RuntimeError('Snapshot reuse fast path was not verified and used')
