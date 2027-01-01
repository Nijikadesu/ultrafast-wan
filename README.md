# UltraFastWan

[简体中文](README_zh.md) · [Reproduction guide](docs/USAGE.md) · [Results](docs/HELDOUT_EVALUATION_V2.md) · [ResearchBoost-Agent disclosure](rba/README.md)

UltraFastWan distills **Wan2.1-T2V-1.3B** into independent 1-, 2-, 4- and 10-step students with FastVideo's bidirectional DMD2 recipe. It includes the training and export tools, opt-in CUDA optimizations and a matched evaluation of each student with and without inference fusion.

## Inference results

Each row compares the **same non-EMA checkpoint** at iteration 4,000. One H100 80 GB generated 64 videos per path from 32 held-out prompts and two seeds. Each request produced 77 frames at 832 × 448 and 16 fps, batch size one.

| Steps | Baseline median (s) | Fused median (s) | Speedup | Fused P95 (s) | Paired SSIM |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3.540 | 2.893 | 1.224× | 3.021 | 0.9589 |
| 2 | 4.148 | 3.402 | 1.219× | 3.506 | 0.9653 |
| 4 | 5.338 | 4.475 | 1.193× | 4.586 | 0.9648 |
| 10 | 9.069 | 7.827 | 1.159× | 8.006 | 0.9671 |

Timing covers text encoding, denoising, VAE decoding and MP4 export after one warm-up. Speedup is the ratio of the two medians. SSIM compares decoded frames from matched baseline and fused videos. For four steps, peak PyTorch allocation fell from 31.15 to 28.35 GiB and first-request time rose from 7.70 to 10.01 s. [Full tables](docs/HELDOUT_EVALUATION_V2.md) separate startup, visual quality, teacher distance and fusion fidelity.

## Training

The training benchmark overlaps CPU EMA updates with GPU work and retains selected FlashAttention-3 outputs during activation checkpointing. On one H100, steady-state time per outer iteration fell from **9.792 to 7.211 s** (1.358×). The timing windows exclude validation and checkpoint I/O. See [training measurements](docs/TRAINING_ACCELERATION.md) for the memory cost and numerical checks.

## Quick start

From the repository root, run the offline checks with Python 3.8+, Bash and Git. They use the standard library and preview the execution plans without installing the GPU runtime or fetching weights.

```bash
git clone https://github.com/Nijikadesu/ultrafast-wan.git
cd ultrafast-wan
python3 tools/verify.py --plans
```

Preview the evaluation separately with `python3 tools/run_heldout_comparison.py`. The repository ships code, pinned references and aggregate metrics. Weights, prompt payloads, generated videos and raw logs are local artifacts.

| Goal | Start here |
| --- | --- |
| Set up Python 3.12, CUDA, FastVideo and FA3 | [Environment](docs/ENVIRONMENT.md) · [Source pins](configs/upstreams.lock.json) |
| Prepare Wan weights and the 5,000 / 8 / 32 prompt splits | [Usage](docs/USAGE.md) · [Data](docs/DATA.md) |
| Check distributed execution and train students | [Smoke test](docs/DAY1.md) · [Training](docs/TRAINING.md) · [Step schedules](docs/STEP_ABLATION.md) |
| Reproduce the comparison | [Evaluation protocol](docs/EXPERIMENTS.md) · [Results](docs/HELDOUT_EVALUATION_V2.md) |
| Explore the implementation | [Architecture](docs/ARCHITECTURE.md) · [All guides](docs/INDEX.md) |

## ResearchBoost-Agent use

[ResearchBoost-Agent (RBA)](rba/README.md) guided profiling, candidate selection and numerical checks for both training and inference. The measurements above use project-specific Wan benchmarks. The upstream autonomous runner and official RBA judge were not used.

## Citation and licenses

Cite the revision you used with [CITATION.cff](CITATION.cff). The [MIT license](LICENSE) covers the project's original code. [Upstream code, model weights and prompts](THIRD_PARTY_NOTICES.md) retain their respective terms. See [sources and attribution](docs/SOURCES.md) for pinned references.
