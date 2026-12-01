# Upstream patches

Store reviewed compatibility patches here with their base commit, checksum,
rationale and validation. The immutable upstream SHA remains unchanged; the
project source lock declares the additional patch and effective source checks
reject undeclared differences. Optimization candidates require their own traced
workflow and must compare against the frozen baseline, not their previous trial.

## FastVideo FA3 masked-varlen compatibility

- Base: FastVideo `a04639fa976d9f27ea0ff0c3febb9e7643ecbc37`.
- Patch: `fastvideo-fa3-varlen-dropout.patch`.
- SHA256: `054dd9099bf4e7973245ebe6f39b65ef89e09c3508d40593591362ff3f4d3c26`.
- Failure: the selected FA3 3.0.1 `flash_attn_varlen_func` rejects the
  `dropout_p` keyword unconditionally passed by the FastVideo cross-attention
  wrapper. Fixed-length FA3 and native normalization pass independently.
- Change: for FA3 only, omit zero dropout from the backend call and reject
  nonzero dropout explicitly. FA2/FA4 continue receiving their original argument.
  Masks, sequence lengths, softmax scale, causal flag, deterministic flag and
  attention computation are unchanged.
- This is a compatibility repair, not a performance optimization. Keep the
  upstream license header and license conditions; project licensing does not
  override dependency licenses.

Apply the locked patch only through the documented project helper. Its default
is a plan; explicit execution verifies the base, patch checksum and worktree,
then checks/applies the patch. Repeated execution recognizes the exact already
applied state. Never reset or overwrite unrelated dependency changes to apply it.

Actual GPU evidence and the tested numerical scope are maintained in
`docs/validation/gpu-environment-2026-11-30.md` after validation; raw failed
attempts and the numerical script stay in ignored run output.
