# SPDX-License-Identifier: Apache-2.0
"""Opt-in FA3-only selective recomputation for the pinned dense Wan model.

Inspired by Faster-SelfForcing's documented SF_SAC policy; implemented against
this project's existing checkpoint loader. No upstream source is patched.
"""
from functools import partial

from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts

from fastvideo.logger import init_logger
from fastvideo.train.callbacks.callback import Callback
from ultrafast_wan.partial_checkpoint_wan import PartialCheckpointWanModel

logger = init_logger(__name__)
FA3_FORWARD = 'flash_attn_3::_flash_attn_forward'


class AttentionCheckpointWanModel(PartialCheckpointWanModel):
    def __init__(self, *, attention_blocks=30, **kwargs):
        if isinstance(attention_blocks, bool) or not isinstance(attention_blocks, int) or attention_blocks < 1:
            raise ValueError('attention_blocks must be a positive integer')
        self.attention_blocks = attention_blocks
        self.attention_saved = 0
        self.attention_reused = 0
        super().__init__(retain_blocks=1, **kwargs)

    def _policy(self, ctx, func, *args, **kwargs):
        if func.name() == FA3_FORWARD:
            if kwargs.get('out_') is not None or (len(args) > 6 and args[6] is not None):
                raise RuntimeError('Selective FA3 retention requires functional output allocation')
            if ctx.is_recompute:
                self.attention_reused += 1
            else:
                self.attention_saved += 1
            return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_RECOMPUTE

    def _retain_tail(self, module):
        blocks = module.blocks
        if self.attention_blocks > len(blocks):
            raise ValueError('attention_blocks exceeds Wan block count')
        for index, (name, block) in enumerate(list(blocks.named_children())):
            options = {}
            if index >= len(blocks)-self.attention_blocks:
                options['context_fn'] = partial(create_selective_checkpoint_contexts, self._policy)
            blocks.register_module(name, checkpoint_wrapper(block, preserve_rng_state=False, **options))
        logger.info('FA3 selective checkpoint: %d/%d blocks; op=%s',
                    self.attention_blocks, len(blocks), FA3_FORWARD)
        return module


class AttentionCheckpointCounters(Callback):
    def on_training_step_end(self, method, loss_dict, iteration=0):
        metrics = {}
        for role in ('student', 'critic'):
            model = getattr(method, role)
            if isinstance(model, AttentionCheckpointWanModel):
                metrics['fa3_sac/'+role+'/saved'] = model.attention_saved
                metrics['fa3_sac/'+role+'/reused'] = model.attention_reused
        if method.tracker is not None:
            method.tracker.log(metrics, iteration)

    def on_train_end(self, method, iteration=0):
        for role in ('student', 'critic'):
            model = getattr(method, role)
            if isinstance(model, AttentionCheckpointWanModel):
                if min(model.attention_saved, model.attention_reused) == 0:
                    raise RuntimeError('FA3 selective checkpoint never saved/reused attention for '+role)
                logger.info('FA3 selective checkpoint %s saved=%d reused=%d',
                            role, model.attention_saved, model.attention_reused)
