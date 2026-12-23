# Wan DMD2 training optimization

Owner request (2026-12-06): investigate ResearchBoost-Agent and attempt to speed up the existing DMD training process. This supersedes the historical preparation-only milestone for this task. No full 4000-step retraining or publication is requested here.

## Fixed workload

Use the original formal run's resolved configuration and existing native-conversion-v1 assets. Target: four H100s, batch one per rank, one accumulation round, 77 frames at 448×832, student update every fifth outer iteration, critic every iteration, original learning rates/losses, FP32 masters and optimizer state, existing BF16 compute and FA3, full activation checkpointing, EMA every iteration. Keep validation and checkpoint cadence when measuring the real training process.

The owner explicitly confirmed single-GPU optimization validation first, with four GPUs to be supplied later. Only one H100 is currently visible. Local profiling retains per-rank shapes and batch but uses world size one; parameter/optimizer memory and communication differ. It cannot establish a four-rank end-to-end speedup. Never substitute reduced frames, resolution, precision or student update frequency to make a candidate look faster.

## RBA usage and scope

Pinned RBA: `223a085a297ca3ca058ad1cca56f034afe3bbac7`. Its `tasks/dmd2` fixture targets Stable Diffusion, not Wan. Follow `docs/run-a-task.md` and `goal/templates/FORMULATOR_BRIEF.md` for a new task; do not run that fixture or reuse its numerical thresholds on Wan. Generic `numerics/` is unchanged and its hashes are recorded locally.

This session performs task formulation and development checks. RBA's autonomous launcher normally sets up a task home and uses claw-orchestrator. Those defaults conflict with this workspace's requirement to preserve real HOME and shared CLI settings; the current session uses the existing environment without invoking setup_home or installing a second agent service. No autonomous RBA launch or official PASS is implied.

Before official optimization acceptance, implement and freeze the Wan adapter (real step, data replay, RNG, both optimizers, EMA, state and resume), prove repeatability in two baseline recordings, test negative controls and freeze the evaluator. N1 needs six-seed baseline calibration before seeing candidate trajectory results. Initial candidates are limited to N0-equivalent changes; no precision change is authorized by this task specification.

## Profiling and validation

`profile_wan.py` defaults to a plan and requires `--execute`. It builds the actual FastVideo roles and runs the actual Trainer; it adds record_function scopes and uses torch.profiler to inspect the two DMD phases. Validation and checkpoint events are excluded only from this development profile. Original logs account for those events separately; they remain required for final event-inclusive measurement.

Changes remain opt-in project callbacks or isolated candidates, leaving the checksum-pinned FastVideo baseline intact. Component bitwise tests are diagnostics, not a full-training gate. Final acceptance requires the frozen judge, independent baseline–candidate–baseline timing, unchanged workload counters, full-state checkpoint/resume and validation on the target four-rank topology. Startup, steady state, event overhead and failed attempts must be reported separately.
