# SPDX-License-Identifier: Apache-2.0
"""Experimental FP32 Wan VAE normalization fusion with explicit error gates."""
import torch
import triton
import triton.language as tl


@triton.jit
def _normalize(X, G, Y, C: tl.constexpr, S: tl.constexpr, SCALE: tl.constexpr,
               BC: tl.constexpr, BS: tl.constexpr):
    c = tl.arange(0, BC)
    s = tl.program_id(0) * BS + tl.arange(0, BS)
    offset = c[:, None] * S + s[None, :]
    mask = (c[:, None] < C) & (s[None, :] < S)
    x = tl.load(X + offset, mask, other=0).to(tl.float32)
    norm = tl.sqrt(tl.sum(x * x, axis=0))
    norm = tl.maximum(norm, 1.0e-12)
    normalized = tl.div_rn(x, norm[None, :])
    scaled = normalized * SCALE
    gamma = tl.load(G + c, c < C, other=0)
    result = scaled * gamma[:, None] + 0.0
    tl.store(Y + offset, result, mask)


class VAEFullRMSFusion:
    def __init__(self, vae):
        from fastvideo.models.wan.vae import WanRMS_norm
        self.calls = self.fallbacks = 0
        self.verified = set()
        self.originals = []
        for module in vae.modules():
            if type(module) is WanRMS_norm:
                original = module.forward
                self.originals.append((module, original))
                module.forward = self.wrap(module, original)
        if not self.originals:
            raise RuntimeError('No pinned Wan RMS modules found')

    def wrap(self, module, original):
        def forward(x):
            supported = (not torch.is_grad_enabled() and x.is_cuda
                and x.dtype in (torch.bfloat16, torch.float32) and x.is_contiguous()
                and x.ndim in (4, 5) and x.shape[0] == 1
                and torch.is_autocast_enabled('cuda') and module.channel_first
                and module.gamma.dtype == torch.float32 and module.gamma.is_contiguous()
                and isinstance(module.bias, float) and module.bias == 0.0)
            if not supported:
                self.fallbacks += 1
                return original(x)
            result = torch.empty_like(x, dtype=torch.float32)
            channels = x.shape[1]
            spatial = x.numel() // channels
            _normalize[(triton.cdiv(spatial, 32),)](
                x, module.gamma, result, channels, spatial, module.scale,
                triton.next_power_of_2(channels), 32, num_warps=8, enable_fp_fusion=False)
            key = (tuple(x.shape), x.dtype)
            if key not in self.verified:
                reference = original(x)
                torch.testing.assert_close(result, reference, atol=2e-5, rtol=2e-5)
                self.verified.add(key)
            self.calls += 1
            return result
        return forward

    def diagnostics(self):
        return dict(calls=self.calls, fallbacks=self.fallbacks,
                    verified_shapes=len(self.verified), modules=len(self.originals))

    def close(self):
        for module, original in self.originals:
            module.forward = original
