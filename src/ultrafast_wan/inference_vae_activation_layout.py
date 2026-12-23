# SPDX-License-Identifier: Apache-2.0
"""Experimental decoder RMS/SiLU/BF16 fusion; requires paired quality validation."""
import torch
import triton
import triton.language as tl
from ultrafast_wan.inference_vae_rms import VAEFullRMSFusion


@triton.jit
def _activated_norm(X, G, Y, C: tl.constexpr, S: tl.constexpr, CS: tl.constexpr,
                    TS: tl.constexpr, HW: tl.constexpr, SCALE: tl.constexpr, BC: tl.constexpr, BS: tl.constexpr):
    c = tl.arange(0, BC)
    s = tl.program_id(0) * BS + tl.arange(0, BS)
    mask = (c[:, None] < C) & (s[None, :] < S)
    x = tl.load(X + c[:, None]*CS + (s[None, :]//HW)*TS + s[None, :]%HW, mask, other=0).to(tl.float32)
    norm = tl.maximum(tl.sqrt(tl.sum(x*x, axis=0)), 1.0e-12)
    value = tl.div_rn(x, norm[None, :]) * SCALE
    gamma = tl.load(G+c, c<C, other=0)
    value = value*gamma[:, None]+0.0
    activated = tl.div_rn(value, 1.0+tl.exp(-value))
    tl.store(Y+c[:, None]*S+s[None, :], activated, mask)


class VAEActivationLayoutFusion:
    def __init__(self, vae):
        from fastvideo.models.wan.vae import WanResidualBlock, WanRMS_norm
        self.calls = self.fallbacks = 0
        self.verified = set()
        self.originals = []
        self.activations = []
        # Scope to the decoder; the encoder and training path are not candidates.
        decoder = vae.decoder
        for block in decoder.modules():
            if type(block) is WanResidualBlock:
                if not isinstance(block.nonlinearity, torch.nn.SiLU) or block.training:
                    raise RuntimeError('Expected evaluation decoder SiLU residual block')
                activation = block.nonlinearity
                for norm in (block.norm1, block.norm2):
                    if type(norm) is not WanRMS_norm:
                        raise RuntimeError('Unexpected decoder norm')
                    original = norm.forward
                    self.originals.append((norm, original))
                    norm.forward = self.wrap(norm, original, activation)
                self.activations.append((block, activation))
                block.nonlinearity = torch.nn.Identity()
        if not isinstance(decoder.nonlinearity, torch.nn.SiLU) or decoder.training:
            raise RuntimeError('Expected evaluation decoder SiLU head')
        activation = decoder.nonlinearity
        original = decoder.norm_out.forward
        self.originals.append((decoder.norm_out, original))
        decoder.norm_out.forward = self.wrap(decoder.norm_out, original, activation)
        self.activations.append((decoder, activation))
        decoder.nonlinearity = torch.nn.Identity()
        if not self.originals:
            raise RuntimeError('No decoder residual blocks found')

    def wrap(self, module, original, activation):
        def forward(x):
            spatial_contiguous = (x.ndim == 5 and x.stride(-1) == 1
                and x.stride(-2) == x.shape[-1])
            supported = (not torch.is_grad_enabled() and x.is_cuda and spatial_contiguous
                and x.shape[0] == 1 and x.dtype in (torch.bfloat16, torch.float32)
                and torch.is_autocast_enabled('cuda') and torch.get_autocast_dtype('cuda') == torch.bfloat16
                and module.channel_first and module.gamma.dtype == torch.float32
                and module.gamma.is_contiguous() and isinstance(module.bias,float) and module.bias == 0.0)
            if not supported:
                self.fallbacks += 1
                return activation(original(x))
            c = x.shape[1]; s = x.numel()//c
            result = torch.empty(x.shape, device=x.device, dtype=torch.bfloat16)
            _activated_norm[(triton.cdiv(s,32),)](x,module.gamma,result,c,s,x.stride(1),x.stride(2),x.shape[-2]*x.shape[-1],module.scale,
                triton.next_power_of_2(c),32,num_warps=8,enable_fp_fusion=False)
            key = (tuple(x.shape),tuple(x.stride()),x.dtype)
            if key not in self.verified:
                reference = activation(original(x)).to(torch.bfloat16)
                torch.testing.assert_close(result,reference,atol=.03125,rtol=.02)
                self.verified.add(key)
            self.calls += 1
            return result
        return forward

    def diagnostics(self):
        return dict(calls=self.calls,fallbacks=self.fallbacks,verified_shapes=len(self.verified),modules=len(self.originals))

    def close(self):
        for module,original in self.originals:
            module.forward = original
        for block,activation in self.activations:
            block.nonlinearity = activation
