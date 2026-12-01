# UltraFastWan

Reproduce four-step Wan2.1-1.3B distillation and use ResearchBoost-Agent (RBA) to optimize training and inference as two separately verified tasks.

**Status: converted assets and real single-H100 model checks passed.** Native-conversion-v1 is available; eight prompts were GPU-encoded and passed Parquet/actual-reader checks. A normal 50-step Wan teacher video passed full decoding, format and contact-sheet checks. Four-GPU training, student export/generation, RBA and formal benchmarks remain pending. “UltraFast” is a project name, not a measured speed claim. See [status](docs/STATUS.md), [text validation](docs/validation/text-preprocess-2026-12-01.md) and [teacher validation](docs/validation/teacher-video-2026-12-01.md).

[中文入口](README_zh.md) · [Usage guide](docs/USAGE.md) · [Documentation index](docs/INDEX.md) · [Current status](docs/STATUS.md) · [Task board](docs/TASKS.md)

## Scope

- Distill the original pretrained bidirectional Wan1.3B into a four-step student using FastVideo's DMD2 recipe.
- Optimize a frozen four-GPU training task with RBA and verify training behavior.
- Optimize the same student checkpoint's inference path with an inference-specific output judge.
- Evaluate quality, cold start, warm end-to-end latency, memory, and independent-worker throughput.
- Profile pipeline stages; spend at most half a day on measured pipeline hotspots.

The main protocol is **77 frames, 832×448 pixels, 16 FPS**, with student times `[1000, 750, 500, 250]`. VSA joint training, causal conversion, one-step distillation, FP8 training, and single-request multi-GPU parallelism are outside v0.1.

## Start with CPU-only checks

The orchestration tools use Python 3.8+ and Bash; the GPU runtime uses a separate managed Python 3.12 environment. The existing `/opt/conda` installation supplies the Conda manager; project packages belong under `$TOOLS_ROOT/conda-envs/ultrafast-wan`, not in its base environment. A separate `ultrafast-wan-build` prefix holds the CUDA 12.6.85/GCC 12 toolchain.

On the server, enter the project and run `source scripts/activate_project.sh` in Bash. This preserves the workspace's proxy choice and credentials, and adds exact Git trust paths only to the current shell for the shared filesystem. It does not install anything or change global Git configuration.

After the project environment exists, `source scripts/activate_runtime.sh` loads that same workspace initialization, uses `/opt/conda/bin/conda` by default and activates the managed runtime prefix. It does not create or repair an environment; successful activation alone does not prove imports or CUDA readiness.

```bash
python3 tools/verify.py --plans
python3 tools/upstreams.py list --all
# Run installed-runtime checks without a GPU:
bash scripts/day1/preflight.sh --cpu --execute
# Preview the separate model preparation step:
bash scripts/day1/prepare_model.sh --configs-only
```

`tools/verify.py --plans` previews the six core installation/preflight/training-to-inference plans after the checks. Make aliases are also provided where make is available. Day 1 wrappers default to dry-run; the separate native-kernel plan is `bash scripts/day1/build_kernel.sh`. They do not execute their side effects unless the specific action includes `--execute`. See [Day 1](docs/DAY1.md) and [environment preparation](docs/ENVIRONMENT.md) before any execution.

The current glibc 2.31 host requires a source-built native `fastvideo-kernel` wheel. Preview `build_kernel.sh`, then provide its reviewed wheel to `install_env.sh --kernel-wheel /absolute/path/to/the-built-wheel.whl`; the installer checks its dependency metadata. Renaming or retagging an incompatible binary is not a compatibility fix. A built wheel and valid metadata still require ABI/import and GPU validation. The FA3 install plan also includes pinned FA2 `flash-attn==2.8.1`, built from source for Torch 2.12; FastVideo's no-pad/equal-length packed paths still use FA2. `scripts/with_cuda_toolchain.sh` scopes CUDA/GCC selection to a child build command without setting `LD_LIBRARY_PATH`. See the environment guide for build flags and gates.

## Planned execution order

1. Acquire an allocated GPU runtime and review the hardware/backend choice.
2. Fetch immutable source checkouts with `tools/upstreams.py`, apply the checksum-pinned compatibility patch using `tools/apply_source_patches.py --execute`, then verify their exact state.
3. Prepare runtime Torch and the separate build toolchain; build the native kernel wheel, install with `--kernel-wheel`, and validate the selected attention backend. Keep the Conda base unchanged.
4. Complete the authorized single-GPU preflight with `--expected-gpus 1`. This does not satisfy the four-GPU gate.
5. In a later training milestone, acquire/record a model snapshot, pass four-GPU preflight, preprocess smoke text, and train 20 outer iterations on four GPUs. Model execution is offline.
6. Save/restore, export the student with strict reload, and generate in a fresh process using `WanDMDPipeline`.
7. Only after that gate, formulate RBA tasks and start formal experiments.

No environment or model snapshot is bundled. Source pins are in [upstreams.lock.json](configs/upstreams.lock.json); the original teacher revision and asset hashes are pinned in [models.lock.json](configs/models.lock.json) and [wan_teacher_assets.json](configs/wan_teacher_assets.json). Its complete weights are not yet available. [environment.observed.json](configs/environment.observed.json) records the installed package versions, not a portable binary lock. The installer records/requires review of the pinned upstream's CUDA guidance; Day 1 hardware compatibility remains a gate.

## Project layout

| Location | Responsibility |
|---|---|
| `docs/` | Roadmap, experiments, report/blog plans, boundaries, acceptance and handoffs |
| `configs/` | Canonical protocol, immutable upstream pins, smoke overlays and inference settings |
| `scripts/day1/` | Safe-by-default environment/preprocessing/training/export/inference entry points |
| `src/ultrafast_wan/` | Dependency-free controllers; GPU imports execute in the project runtime |
| `tools/` | Source management and repository checks |
| `tests/` | CPU-only safety and command-contract tests |
| `rba/` | Separate training and inference task specifications; adapters remain to be implemented |
| `patches/` | Reviewed upstream changes with baseline and validation provenance |
| `results/` | Reviewed result exports; raw runtime output stays ignored |
| `third_party/`, `artifacts/`, `runs/` | Ignored checkouts, assets and run evidence |

## Documentation and collaboration

- [Seven-day roadmap](docs/ROADMAP.md) and [experiment matrix](docs/EXPERIMENTS.md)
- [Architecture](docs/ARCHITECTURE.md), [agent workflow](docs/WORKFLOW.md), and [acceptance gates](docs/ACCEPTANCE.md)
- [Technical report](docs/REPORT.md), [blog plan](docs/BLOG.md), and [sources](docs/SOURCES.md)
- [Agent contract](AGENTS.md), [contribution guide](CONTRIBUTING.md), and [handoff template](docs/templates/handoff.md)

Each task has an owner, file boundaries, a time/resource budget and acceptance evidence. Planned commands, static checks, GPU smoke tests, numerical verification and measured benchmarks are separate states. Training and inference speedups are separate metrics.

Original project code is MIT licensed. Retain upstream licenses and cite the methods used; see [third-party notices](THIRD_PARTY_NOTICES.md).

## Formal preparation / 正式训练准备

The 5,000/8/32 prompt subset is pinned to a public Self Forcing release with separate data licensing. Data preparation, single-H100 text embeddings, a formal DMD2 launcher and a four-rank NCCL check are documented in [DATA](docs/DATA.md), [TRAINING](docs/TRAINING.md), and [NCCL](docs/NCCL.md). Preparation does not establish four-GPU training or acceleration results; current execution status and pending gates are in [STATUS](docs/STATUS.md). Formal training is not started in this milestone.
