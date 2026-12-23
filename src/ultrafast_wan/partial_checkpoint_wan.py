# SPDX-License-Identifier: Apache-2.0
"""Opt-in, per-role activation retention for the pinned dense Wan model."""
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

from fastvideo.logger import init_logger
from fastvideo.train.models.wan.wan import WanModel
from fastvideo.train.utils.module_state import apply_trainable
from fastvideo.train.utils.moduleloader import load_module_from_path

logger = init_logger(__name__)


class PartialCheckpointWanModel(WanModel):
    def __init__(self, *, retain_blocks=4, **kwargs):
        if isinstance(retain_blocks, bool) or not isinstance(retain_blocks, int) or retain_blocks < 1:
            raise ValueError('retain_blocks must be a positive integer')
        self.retain_blocks = retain_blocks
        super().__init__(**kwargs)

    def _retain_tail(self, module):
        blocks = module.blocks
        if self.retain_blocks >= len(blocks):
            raise ValueError('Retain fewer than all Wan blocks; keep a checkpointed prefix')
        for index, (name, block) in enumerate(list(blocks.named_children())):
            if index < len(blocks)-self.retain_blocks:
                blocks.register_module(name, checkpoint_wrapper(block, preserve_rng_state=False))
        logger.info('Wan partial checkpoint: %d checkpointed, %d retained blocks',
                    len(blocks)-self.retain_blocks, self.retain_blocks)
        return module

    def _load_transformer(self, *, init_from, trainable, disable_custom_init_weights,
                          enable_gradient_checkpointing_type, training_config,
                          transformer_override_safetensor=None, attention_backend=None):
        if not trainable or enable_gradient_checkpointing_type != 'full':
            raise ValueError('PartialCheckpointWanModel requires a trainable role with the original full checkpoint policy')
        # Same pinned loader and trainability/LoRA lifecycle as WanModel; only
        # the pre-FSDP checkpoint wrapper selection differs.
        transformer = load_module_from_path(
            model_path=init_from, module_type='transformer', training_config=training_config,
            disable_custom_init_weights=disable_custom_init_weights,
            override_transformer_cls_name=self._transformer_cls_name,
            transformer_override_safetensor=transformer_override_safetensor,
            attention_backend=attention_backend, pre_fsdp_transform=self._retain_tail)
        if self._enable_lora_if_configured(transformer):
            return transformer
        return apply_trainable(transformer, trainable=trainable)
