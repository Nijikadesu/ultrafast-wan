# Inference profiling and numerical checks

Profiling and candidate validation use a four-step student with a fixed prompt, seed, precision and shape. The [held-out benchmark](../../docs/EXPERIMENTS.md) evaluates the selected path on four independently trained students.

| Program | Purpose |
| --- | --- |
| [profile_wan.py](profile_wan.py) | Load one student, measure first and warm requests, check repeated outputs and capture a pipeline trace. |
| [summarize_trace.py](summarize_trace.py) | Aggregate kernel time by pipeline stage. |
| [bench_wan.py](bench_wan.py) | Check exact outputs for the original, `vae-affine` and `vae-residual` paths. |
| [bench_quality_activation_layout.py](bench_quality_activation_layout.py) | Compare the layout-aware VAE fusion and residual update with saved latent and raw output references. |

Provide a resolved inference configuration and a fresh output path. These examples preview the workload. GPU execution additionally needs `--execute`.

```bash
python rba/inference/profile_wan.py --config "$CONFIG" --output runs/inference-profile
python rba/inference/bench_wan.py --config "$CONFIG" --output runs/inference-check \
  --reference "$BASELINE_RESULTS" --variant baseline
```

## Four-step development checks

The VAE kernel combines normalization, affine scaling, SiLU and BF16 output storage. It reads the actual time and channel strides. The DiT kernel combines the gated residual with the layout conversion. The VAE reduction order can change floating-point outputs. The development check used four prompts, seed 2026 and uncompressed output tensors.

| Metric | Required | Worst observed |
| --- | ---: | ---: |
| Denoising latents | Exact | Exact |
| Video PSNR | ≥ 45 dB | 57.897 dB |
| Worst-frame PSNR | ≥ 40 dB | 55.860 dB |
| Pooled SSIM | ≥ 0.995 | 0.9999853 |
| Temporal error RMSE | ≤ 0.005 | 0.001724 |

Pooled SSIM uses 4 × 4 spatial averaging and a 7 × 7 window. The [held-out fidelity results](../../docs/HELDOUT_EVALUATION_V2.md) use decoded MP4 frames and a different SSIM window. See the [RBA disclosure](../README.md) for the scope of the tools.
