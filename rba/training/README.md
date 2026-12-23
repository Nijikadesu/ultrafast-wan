# Training optimization task

Status: the 2026-12-10 single-H100 independent B–C–B accepted **async EMA + student/critic FA3 attention retention**: 9.79161 → 7.21100 s/outer, **1.3579× / 26.36% less time**, excluding validation/checkpoints. Repeated five-step deterministic diagnostics matched parameters, clipped gradients, Adam, EMA and both RNG states. See [current evidence](../../docs/validation/training-rba-loop-2026-12-10.md), [task boundaries](GOAL.md) and [development protocol](protocol-development-v1.json). No official RBA PASS, full-training quality or four-rank speedup has been established.

ResearchBoost-Agent is a task formulation, profiling, optimization and frozen-judge workflow. The pinned DMD2 example targets Stable Diffusion; it is not a drop-in Wan launcher. Read the local pinned `third_party/ResearchBoost-Agent/docs/run-a-task.md`, `goal/templates/FORMULATOR_BRIEF.md` and `docs/judge.md`. Use the existing environment and weights; do not run example asset download/environment setup scripts.

Profile the existing real Wan Trainer, retaining the original per-rank workload:

```bash
source scripts/activate_project.sh
"$UF_PYTHON" rba/training/profile_wan.py \
  --config "$ORIGINAL_RUN_CONFIG" --output "$NEW_PROFILE_DIR"
# After reviewing the plan, execute on one allocated idle H100:
OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 \
FASTVIDEO_ATTENTION_BACKEND=FLASH_ATTN FASTVIDEO_FA4=0 \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled \
  "$UF_PYTHON" -m torch.distributed.run --standalone --nproc_per_node=1 \
  rba/training/profile_wan.py --config "$ORIGINAL_RUN_CONFIG" \
  --output "$NEW_PROFILE_DIR" --execute
```

The profile excludes validation and checkpoint events and therefore cannot measure the full training process. The original run logs are retained for event accounting. Keep local and target topologies separate: world-size-one FSDP stores more state per rank and does not reproduce four-rank collectives.

Preserve data/order, precision, losses, learning rates, batch, updates, teacher freezing, both optimizers, EMA, RNG and checkpoint recovery. Freeze the task-specific adapter and judge before accepting candidates. Component tests and profiled timings are diagnostics; do not label them official PASS or end-to-end speedups.

Record formulation cost; at least six baseline seeds if the statistical gate is needed; candidate paired trajectory; timing; final independent verification; accepted/rejected patches and total GPU/API cost. See [workflow](../../docs/WORKFLOW.md), [experiments](../../docs/EXPERIMENTS.md), and the [handoff template](../../docs/templates/handoff.md).

The current experimental callback is `ultrafast_wan.pinned_ema.PinnedEMACallback`, selected only by replacing `callbacks.ema._target_` in an independent candidate configuration. Leave decay/start_iter and all other training settings intact. Outside the development harness, include `$PROJECT_ROOT/src` on the child process's `PYTHONPATH`. This is not a recommended production default until target-topology acceptance.

`bench.py` uses the same real Trainer driver. `--mode screen` performs a fixed short development screen (5 warmup + 2×5 measured outer iterations); `--mode profile` uses torch.profiler. Both require a fresh output directory and explicit `--execute`. A screen is not an official `check` verdict. Details and measured evidence: [training investigation](../../docs/validation/training-rba-2026-12-06.md).

## Iterative single-GPU development

The owner-authorized continuation is recorded in [the loop report](../../docs/validation/training-rba-loop-2026-12-06.md). `loop_bench.py --mode numeric --steps 5 --deterministic-attention` records all student/critic parameters, clipped gradients, Adam tensors, EMA and RNG hashes. The deterministic FA3 override is a diagnostic stand-in applied to both arms, never an optimized timing configuration. The default screen uses original FA3 behavior; it drains asynchronous EMA at synchronized boundaries.

`AsyncEMACallback` is selected with `callbacks.ema._target_ = ultrafast_wan.async_ema.AsyncEMACallback` in an independent copy of the original resolved config, preserving decay and all other settings. It remains experimental until the recorded gates pass; do not replace production defaults based on a component result. Additional residency, partial-checkpoint and deferred-norm candidates are separately gated in the loop report.

For the final event-excluded B–C–B measurement (plan first):

```bash
source scripts/activate_project.sh
"$UF_PYTHON" rba/training/loop_measure.py \
  --baseline "$ORIGINAL_RUN_CONFIG" --candidate "$CANDIDATE_RUN_CONFIG" \
  --output "$NEW_MEASUREMENT_DIR"
# On the same allocated idle H100, append --execute to run all three processes.
```

This entry freezes source/config hashes, keeps separate logs, polls NVML telemetry, checks workload counters and writes receipts atomically. It requires an installed `pynvml` module in the existing runtime. Measurements omit validation/checkpoint events and are not official RBA numerical or quality verdicts. Do not run CPU/GPU-heavy side jobs during these windows. Existing output directories are refused.

The [2026-12-11 follow-up](../../docs/validation/training-rba-loop-2026-12-11.md) tests guarded unchanged-student EMA snapshot reuse. Full-shape and ten-step original-baseline diagnostics passed, but the incremental screen difference was only 0.0946%, below the frozen 2% gate. This candidate is not selected; the accepted async + both-role attention combination remains unchanged.
