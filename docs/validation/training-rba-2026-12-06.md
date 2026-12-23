# Wan DMD training optimization investigation

The owner requested RBA usage review and an attempt to accelerate the existing DMD training process. The target remains the original four-H100 workload. The owner confirmed single-GPU validation first and four-GPU resources later. Only one H100 80GB HBM3 is visible locally; local results cannot establish a target-topology speedup.

## Method and reproducibility

Pinned ResearchBoost-Agent `223a085a297ca3ca058ad1cca56f034afe3bbac7` provides formulation, profiling, action-ladder, numerical-validation and measurement guidance. The upstream DMD2 fixture is a Stable Diffusion workload; its assets, adapter and thresholds do not apply to Wan. The current task uses its skills and kernel-utilization tool, with a Wan development harness; an autonomous claw-orchestrator session and official whole-training judge have not been launched.

FastVideo remains at the existing immutable commit plus the exact compatibility patch in `configs/upstreams.lock.json`; no upstream tracked file is edited. Existing teacher weights and 5,000 training embeddings are reused. Source and generic-judge hashes are in the ignored `runs/rba-training-20261206/source-manifest.json`. Task boundaries: [GOAL](../../rba/training/GOAL.md).

The real Trainer runs with original per-rank batch one, 77 frames at 448×832, FP32 masters, existing BF16 compute, FA3, full activation checkpointing, original losses/LRs and student update interval five. Local world size is one. The development profile/screen omit validation and checkpoints, use an explicit no-op tracker and therefore do not measure the full event-inclusive training process. Neither shortened warmup/windows nor local topology are substitutes for the frozen official judge.

## Evidence before candidate timing

Historical tqdm accounting (one-second resolution) totals 33,270 seconds over the original 4,000 iterations. Critic-only boundaries total 21,611 seconds (3,200 observations); non-event student-update boundaries total 10,434 seconds (780); checkpoint/validation boundaries total 1,225 seconds (20, including their training iteration). The latter is not pure checkpoint overhead. Raw accounting: `historical-accounting.json`.

Profile r1 was stopped because the one-process launcher lacked the original multi-process CPU-thread default. Profile r2 fixed OMP and Torch intra-op threads to one, ran all six iterations and wrote a Chrome trace plus operator summaries. It then failed in the same W&B tracker finalization seen in the formal run; it is not recorded as exit-zero success. Explicit `trackers=["none"]` fixes the development launch configuration: an empty project name is normalized back to `fastvideo`, and an empty tracker list enables W&B.

Profile r2's captured student-update and critic-only iterations show EMA callback CPU host ranges of 2.398 and 2.303 seconds. These include waits and are not exclusive GPU times or benchmark numbers. The pinned RBA kernel tool confirms FA3 forward/backward kernels. Its GPU-kernel busy fraction is 79.0% of its 20.187-second trace window; it does not include memcpy as compute, and its nominal bandwidth default is not a measured bandwidth result. Hardware counters and a calibrated bandwidth model are unavailable.

The existing FastVideo `step_time_sec` metric is calculated before `on_training_step_end` (EMA), checkpoint saves and validation. It cannot measure the benefit of this EMA change. The development screen therefore places synchronized window boundaries after the EMA callback and includes intervening data loading, forward/backward, clipping, optimizer steps, logging and EMA. Checkpoint/validation events remain excluded and explicitly pending.

## Candidate

[Experimental pinned EMA](../../src/ultrafast_wan/pinned_ema.py) retains upstream CPU FP32 `mul_` then `add_`, parameter ordering, update cadence and state keys. It stages all local CUDA FP32 shards in pinned CPU buffers, waits for one CUDA event, then performs the original arithmetic. Unsupported devices/dtypes/modes use the original implementation. The first live update compares all outputs bitwise to the original method; a mismatch restores reference EMA state and disables the fast path with a warning.

This consumes one additional local-shard-sized pinned host staging allocation (5,675,987,200 bytes in the single-rank full-model fixture); it is not a GPU-memory-saving optimization. The normal training configuration remains unchanged. `PinnedEMACallback` is an explicit experimental `_target_`; project `src` must be on the child Python path when used outside the development harness.

The component diagnostic passed 825 real tensor shapes × 3 updates = 2,475 equality comparisons. It checked unchanged source parameters and global RNG, an EMA state-dict roundtrip and CPU/BF16 fallback paths. All three full-model updates used the fast path. The test's first attempt failed before any candidate check due to a missing project import path; the corrected runner and both evidence records are retained. This is not a full DCP resume or whole-training numerical judge PASS.

## Completed single-H100 development screen

Three fresh processes completed successfully on the same idle H100 (same UUID and 700 W power limit recorded privately). Each ran 15 real outer iterations: five warmup, then two windows of five. Every window includes one student update and five critic updates. No profiler was enabled. The candidate config differs from the original only in the EMA callback target; the harness applies identical local-topology, tracker and output adaptations to all three runs.

| Process | Steps 6–10 (s/outer) | Steps 11–15 (s/outer) |
| --- | ---: | ---: |
| Baseline A | 9.7241 | 9.7471 |
| Pinned EMA candidate | 8.8082 | 8.7554 |
| Baseline B | 9.7391 | 9.7342 |

The pooled baseline mean is **9.7361 s/outer**, versus **8.7818 s/outer** for the candidate: an observed **1.1087× speed ratio / 9.80% time reduction** in this short development screen. Do not extrapolate this to the original 4,000-step run or four-rank throughput. Initialization and the first live equivalence check are outside measured windows; first candidate iteration took approximately 32.1 seconds including that check. Checkpoint and validation costs are excluded.

All three runs reached 15 iterations with finite logged metrics and identical forward/backward-call and update-schedule counters. The candidate performed 15 fast EMA updates, zero fallbacks, with its first live bitwise verification passed. Peak allocated GPU memory was 57,192,554,496 bytes in all three runs; extra pinned CPU storage was 5,675,987,200 bytes for the candidate. The optimization is retained as an explicit experimental callback, not enabled in normal training configs.

Logged whole-training trajectories are **not bitwise repeatable**: baseline B versus A has maximum absolute total-loss difference 0.0146160; candidate versus A has 0.00683367. These are observations, not calibrated tolerance thresholds or evidence of whole-training equivalence. Even baseline gradient norms differ. The baseline repeatability gate must therefore be resolved before an N0 whole-training verdict; do not retroactively relax thresholds based on these results. The EMA component check remains a separate bitwise diagnostic.

Receipts: `screen-processes.json` (commands, exit codes, hardware and wall time), `screen-summary.json`, and each `screen-{baseline-a,candidate,baseline-b}/{completion,metrics,screen,config,manifest,runtime}.json`, plus adjacent logs. Driver/candidate and generic numerics hashes remained unchanged across the experiment. `baseline-integrity.json` verifies the original FastVideo SHA and exact sole compatibility patch.

The three screen processes consumed 1,083.34 seconds of single-GPU allocation wall time (0.301 GPU-hours, including loading/teardown, not active GPU compute time). The interval from source-manifest freeze to the final screen exit was 2,100.95 seconds (0.584 single-GPU reservation-hours); this broader interval includes profiling, component validation, failures and idle/editing time, and is not an exact utilization-based GPU cost. API cost is not available from this session. Failed profile/import attempts remain archived rather than omitted.

## Remaining acceptance

A complete frozen Wan adapter, baseline numerical repeatability, negative controls, complete-state resume, target four-rank independent B–C–B timing and event-inclusive validation are still required before promotion. Any N1 candidate requires baseline multi-seed calibration before evaluating candidate trajectories. No formal speedup or quality-preservation conclusion is established at this point.

Private scripts, exact commands, configs, logs, traces, hashes, failed attempts and measured screen windows are under `runs/rba-training-20261206/`. Component result: `ema-component-r2/result.json`. The developer short-screen protocol is frozen in `screen-protocol.json` before timing: five warmup iterations, two consecutive five-iteration windows, independent baseline–candidate–baseline processes, no profiler. This short screen is explicitly not the 20 + 35×3 official measurement protocol.

## Repository acceptance and handoff

`PYTHONDONTWRITEBYTECODE=1 python3 tools/verify.py --plans` completed with 122 offline tests passed and all configured dry-run plans. Final `tools/check_repo.py` passed (34 Python, 18 shell, 21 JSON, 213 Markdown links); the RBA Python entry files also passed explicit AST parsing. `git diff --check`, workspace-wrapper checks, scoped public-path/hostname/IP/key-pattern checks and absence of tracked generated assets passed. Verification logs and `final-audit.json` remain private beside experiment evidence. No commit, push or full retraining was performed. GPU allocation was idle with 0 MiB used after the three screens.

The current single-GPU development deliverable is complete. Next gates are baseline repeatability diagnosis and a frozen Wan whole-state judge, then checkpoint/validation-inclusive measurement and four-rank replay once resources are supplied. Candidate and driver hashes are preserved in the screen freeze; future code/protocol changes must create a new version and fresh evidence directories. Do not rewrite this experiment's protocol or reported acceptance scope.
