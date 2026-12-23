# SPDX-License-Identifier: Apache-2.0
"""Development candidate: materialize norm logs after optimizer scheduling."""
from fastvideo.train.callbacks.grad_clip import GradNormClipCallback
from fastvideo.train.utils.lora import sync_replicated_lora_gradients
from fastvideo.training.training_utils import clip_grad_norm_while_handling_failing_dtensor_cases


class DeferredGradNormClipCallback(GradNormClipCallback):
    """Same clipping kernel; only defer host scalar reads to the step-end hook.

    Restricted to the original dense DMD configuration. Optional sanitation and
    unclipped-norm measurement retain the upstream implementation.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._pending_norms = {}
        self.deferred_steps = 0

    def on_before_optimizer_step(self, method, iteration=0):
        if self._pending_norms:
            raise RuntimeError('Previous gradient norms were not consumed')
        if self._sanitize_non_finite or self._measure_unclipped_grad_norms or self._max_grad_norm <= 0:
            return super().on_before_optimizer_step(method, iteration=iteration)
        self.last_grad_norms = {}
        self.last_non_finite_grad_counts = {}
        getter = getattr(method, 'get_grad_sanitize_targets', method.get_grad_clip_targets)
        for name, module in getter(iteration).items():
            sync_replicated_lora_gradients(module)
            self.last_non_finite_grad_counts[name] = 0
        for name, module in method.get_grad_clip_targets(iteration).items():
            norm = clip_grad_norm_while_handling_failing_dtensor_cases(
                list(module.parameters()), self._max_grad_norm, foreach=None)
            self._pending_norms[name] = norm
        self.deferred_steps += 1

    def on_training_step_end(self, method, loss_dict, iteration=0):
        tracker = getattr(method, 'tracker', None)
        for name, value in self._pending_norms.items():
            norm = float(value.item()) if value is not None else 0.0
            self.last_grad_norms[name] = norm
            if self._log_grad_norms and tracker is not None and norm > 0.0:
                tracker.log({f'grad_norm/{name}': norm}, iteration)
        self._pending_norms.clear()
