# SPDX-License-Identifier: Apache-2.0
"""Opt-in Wan VAE RMS affine fusion; original normalization stays unchanged."""
import os
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

@triton.jit
def _affine(X,G,Y,N:tl.constexpr,C:tl.constexpr,S:tl.constexpr,SCALE:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    v=tl.load(X+i,i<N,other=0).to(tl.float32)
    # Preserve the actual normalization dtype (autocast may promote to FP32).
    scaled=(v*SCALE).to(X.dtype.element_ty).to(tl.float32)
    gamma=tl.load(G+(i//S)%C,i<N,other=0)
    y=scaled*gamma+0.0
    tl.store(Y+i,y,i<N)

class VAEAffineFusion:
    def __init__(self,vae):
        from fastvideo.models.wan.vae import WanRMS_norm
        self.calls=0;self.fallbacks=0;self.verified=set();self.originals=[]
        for module in vae.modules():
            if type(module) is WanRMS_norm:
                original=module.forward;self.originals.append((module,original));module.forward=self.wrap(module,original)
        if not self.originals:raise RuntimeError('No pinned Wan RMS modules')
    def wrap(self,module,original):
        def forward(x):
            supported=(not torch.is_grad_enabled() and x.is_cuda and x.dtype==torch.bfloat16 and x.is_contiguous() and module.channel_first and module.gamma.dtype==torch.float32 and module.gamma.is_contiguous() and isinstance(module.bias,float) and module.bias==0.0 and x.ndim in (4,5))
            if not supported:self.fallbacks+=1;return original(x)
            norm=F.normalize(x,dim=1)
            result=torch.empty_like(norm,dtype=torch.float32)
            _affine[(triton.cdiv(x.numel(),512),)](norm,module.gamma,result,x.numel(),x.shape[1],x.numel()//(x.shape[0]*x.shape[1]),module.scale,512,enable_fp_fusion=False)
            key=(tuple(x.shape),x.dtype)
            if key not in self.verified:
                reference=original(x)
                if not torch.equal(result,reference):
                    destination=os.environ.get('WAN_AFFINE_DIAGNOSTIC')
                    if destination:
                        torch.save({'norm':norm.detach().cpu(),'gamma':module.gamma.detach().cpu(),'scale':module.scale,'reference':reference.detach().cpu(),'result':result.detach().cpu()},destination)
                    raise RuntimeError('VAE affine first-live exact comparison failed')
                self.verified.add(key)
            self.calls+=1
            return result
        return forward
    def close(self):
        for module,original in self.originals:module.forward=original
    def diagnostics(self):return {'calls':self.calls,'fallbacks':self.fallbacks,'verified_shapes':len(self.verified),'modules':len(self.originals)}
