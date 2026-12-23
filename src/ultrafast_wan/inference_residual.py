# SPDX-License-Identifier: Apache-2.0
"""Opt-in exact Wan MLP residual fusion for BF16 inference streams."""
import torch
import triton
import triton.language as tl


@triton.jit
def _residual(R, U, G, Y, L: tl.constexpr, D: tl.constexpr,
              RS: tl.constexpr, RD: tl.constexpr,
              BS: tl.constexpr, BD: tl.constexpr):
    rows = tl.program_id(0) * BS + tl.arange(0, BS)
    cols = tl.program_id(1) * BD + tl.arange(0, BD)
    # Read the transposed residual as tiles, then write the stream contiguously.
    residual = tl.load(R + cols[:, None] * RD + rows[None, :] * RS,
                       (cols[:, None] < D) & (rows[None, :] < L), other=0).trans().to(tl.float32)
    update = tl.load(U + rows[:, None] * D + cols[None, :],
                     (rows[:, None] < L) & (cols[None, :] < D), other=0).to(tl.float32)
    gate = tl.load(G + cols, cols < D, other=0)
    product = update * gate[None, :]
    result = residual + product
    tl.store(Y + rows[:, None] * D + cols[None, :], result,
             (rows[:, None] < L) & (cols[None, :] < D))


class InferenceResidualFusion:
    def __init__(self, transformer):
        from fastvideo.models.wan.transformer import WanTransformerBlock
        self.originals = []
        self.calls = self.fallbacks = 0
        self.verified = set()
        for block in transformer.modules():
            if type(block) is WanTransformerBlock:
                module = block.mlp_residual
                original = module.forward
                self.originals.append((module, original))
                module.forward = self.wrap(original)
        if not self.originals:
            raise RuntimeError('No pinned Wan blocks found')

    def wrap(self, original):
        def forward(residual, update, gate):
            supported = (
                not torch.is_grad_enabled() and isinstance(gate, torch.Tensor)
                and all(x.is_cuda for x in (residual, update, gate))
                and update.is_contiguous() and gate.is_contiguous()
                and residual.dtype == update.dtype == torch.bfloat16
                and gate.dtype == torch.float32 and residual.ndim == 3
                and residual.shape == update.shape and residual.shape[0] == 1
                and tuple(gate.shape) == (1, 1, residual.shape[-1])
            )
            if not supported:
                self.fallbacks += 1
                return original(residual, update, gate)
            result = torch.empty(residual.shape, device=residual.device, dtype=residual.dtype)
            _residual[(triton.cdiv(result.shape[1], 32), triton.cdiv(result.shape[2], 64))](
                residual, update, gate, result, result.shape[1], result.shape[2],
                residual.stride(1), residual.stride(2), 32, 64,
                num_warps=4, enable_fp_fusion=False)
            key = (tuple(residual.shape), residual.stride())
            if key not in self.verified:
                reference = original(residual, update, gate).to(residual.dtype)
                if not torch.equal(result, reference):
                    raise RuntimeError('Residual fusion first-live exact comparison failed')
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
