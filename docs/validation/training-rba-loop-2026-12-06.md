# Single-H100 training infrastructure optimization loop

Owner explicitly requested continuing the optimization loop to practical limits after the initial pinned-EMA screen. This is authorized single-GPU development; four-rank resources and formal long training remain out of scope. The previous [experiment](training-rba-2026-12-06.md) and its frozen source/protocol remain intact.

## Loop rules and evidence

Use the pinned ResearchBoost-Agent numerics, action-ladder, FSDP multi-forward and measurement skills. Retain teacher/assets/data, per-rank batch one, 77 frames at 448×832, master/compute precision, losses, optimizer and EMA cadence. Every candidate is compared with the original baseline, not merely the last winner. Do not infer full-training quality from component checks. Independent processes, fresh directories and frozen source hashes precede timing. Finish all asynchronous work at measurement boundaries and before state consumption.

Evidence family: `runs/rba-loop-20261206/`. Its `protocol-v2.json` freezes initial candidates, diagnostics, measurement policy and source hashes; `processes.json` records exact commands, hardware, start/end and exit codes, including failures. Full datasets, configs, logs and tensors stay ignored. An autonomous external orchestrator is not installed; this session drives the queue using the pinned RBA methodology and tools.

## Iteration 1: investigate repeatability

A same-input three-repeat FA3 BF16 diagnostic at `[1,4096,12,128]` found identical forward, dK and dV, but default-path dQ varied (maximum absolute difference 0.00048828125). FA3 `deterministic=True` produced exact outputs/all three gradients across those repeats. This isolates a source of nondeterminism, not proof that it is the only source in the full Trainer. The deterministic switch is used only as an explicitly labeled numerical diagnostic stand-in on both arms; default attention remains in timing runs. Raw evidence: `attention-repeat.json` and its script/log.

## Iteration 2: overlap CPU EMA

[Async EMA](../../src/ultrafast_wan/async_ema.py) snapshots FP32 local shards into pinned CPU staging on the training CUDA stream before the next optimizer can be queued. One worker waits for the copy event and performs the unchanged CPU mul/add sequence. The main thread waits before reusing staging, consuming/saving/loading EMA, applying validation weights and exiting normally. Worker exceptions propagate. The original first-update comparison and unsupported-mode fallback remain.

The proposed optimization removes CPU EMA arithmetic from the critical path where the next iteration's GPU work can overlap it. It does not skip updates, delay checkpoints past their schedule or hide pending work from timing. Component tests include immediate post-enqueue parameter mutation, fresh-object state restore and validation weight swapping/restoration. Results are pending until receipts are present.

## Iteration 3: recomputation versus available memory

A separate development-only partial-activation-checkpoint candidate retains alternate blocks' activations, preserving model operations and checking gradients/optimizer state against the original. It may exceed the single-GPU memory budget and will be rejected if so. No default training configuration or pinned upstream file is modified. Actual outcomes, not configuration availability, determine whether it advances.

## Iteration 4: defer gradient-norm scalar reads

[Deferred norm callback](../../src/ultrafast_wan/deferred_grad_clip.py) calls the exact upstream clipping helper, retains gradient synchronization and clipping, and materializes the norm for logging at step end after the optimizer has been queued. This is a synchronization candidate, not an optimizer replacement. Nondefault sanitation/unclipped-norm modes fall back to upstream. The original per-step norm values remain logged. It advances only if the full-state numerical diagnostic matches the original baseline and independent default-FA3 timing resolves a benefit.

Async EMA component receipts passed all 2,475 full-shape comparisons plus queued-snapshot mutation, fresh-object restore, apply/restore, RNG and fallback checks. Queue revision 1 stopped safely on a GPU-idle race during component teardown. Diagnostic revision 2 was interrupted before results after finding that upstream varlen explicitly overrides the initial deterministic default. Version 3 forces the diagnostic keyword for both FA3 entry points; prior evidence and source are retained. No tolerance was widened and no candidate result was used to redefine a pass.

The two independent five-iteration deterministic diagnostic baselines matched all recorded student/critic parameters and clipped gradients (825 each per role), both Adam states (825 entries per role), 825 EMA tensors and CPU/CUDA RNG. The async candidate then matched every category against the original baseline. This is a five-step diagnostic with deterministic attention, not default-FA3 full-training quality acceptance or a complete checkpoint/resume test.

## Iteration 5: FSDP multi-forward residency and bounded retention

[Iteration residency](../../src/ultrafast_wan/fsdp_residency.py) follows the pinned RBA multi-forward skill: retain compute parameters across within-iteration forwards, then explicitly reshard all FSDP units before clipping/optimizer and around validation. Its callback must run first and is restricted to the pinned DMD2 method. It is a separate candidate; memory, gradients and optimizer equivalence decide whether it advances.

[Per-role activation retention](../../src/ultrafast_wan/partial_checkpoint_wan.py) permits a smaller critic-only retained tail than the initial alternating-block experiment. The predeclared sweep is 4, 8, 12 blocks; stop at the first numerical mismatch/OOM or peak allocated memory above 70 GiB. Only the largest passing candidate with that headroom receives a timing screen. This bounds the single-H100 search and preserves the original operation count outside backward recomputation. No model/data/precision settings change.

## Final timing entry

[loop_measure.py](../../rba/training/loop_measure.py) defaults to a dry-run. Its executed B–C–B uses fresh processes, freezes project sources/configs, pins the GPU UUID, records 200 ms NVML telemetry, host load/memory and all process costs. Each process warms up for 20 iterations then measures three 35-iteration windows. Pending CPU EMA work is drained at every boundary. It rejects missing artifacts, failed fast paths and non-finite logs; reports window spread, baseline drift, comparable active SM clocks and workload counters. This is a steady-state performance screen, explicitly separate from a numerical/quality verdict and from checkpoint/validation-inclusive latency.

## Storage interruption and recovery

Workspace writes began failing with ENOSPC during the first async timing screen, although filesystem-wide `df` still showed free space. This invalidates that screen. The three completed numerical artifacts survived, but the aggregate `processes.json` was truncated on rewrite. `recovered-numeric-processes.json` explicitly reconstructs commands and success from the preserved runner/DONE markers/completion files; exact aggregate start/end timestamps and per-process hardware strings were lost and are not invented.

Only this task's waiting queues were stopped; no other job was killed. An old Torch 2.6/Python 3.10 wheel in workspace temporary storage was confirmed unused locally and SHA256-identical to a retained copy. Removing that single duplicate freed 766,685,561 bytes and restored workspace writes. The current environment, model assets and raw experiment evidence were not removed. See `storage-recovery.json`.

The measurement/queue receipt writer now uses a same-directory temporary file, fsync and atomic replacement, retaining the prior receipt if a write fails. A fault-injection regression covers ENOSPC behavior. The interrupted timing run remains archived; continuation uses `screen-async-r2` and `processes-resumed.json`. No attempt is made to estimate speed from the interrupted run.

## Iteration 6: compile only no-grad gated residuals

The pinned RBA fusion-patterns skill recommends reusing existing paths, then compiler fusion before handwritten kernels. Wan already opts into its supported no-grad fused residual-normalization path. The separate MLP `ScaleResidual` remains an eager multiply/add followed immediately by a stream-dtype cast. [Compiled residual](../../src/ultrafast_wan/compiled_residual.py) targets only this no-grad path; every grad-enabled call retains the original implementation and backward.

Installed Torch source documents `emulate_precision_casts=True`; its Triton code generator maps this to `enable_fp_fusion=False`. The candidate compiles the original operation order and final caller cast, preserving Python/NumPy/Torch CPU/CUDA RNG around compiler initialization and each first signature. Every first live signature compares exactly against upstream; mismatch/compiler error visibly disables the path. Whole-state diagnostics and zero fallbacks are required before timing. Compile/Triton caches stay in this evidence family; no library or environment rebuild is requested.

## Interim executed outcomes

- Async EMA default-FA3 screen: 7.68994 and 7.63017 s/outer; 15 updates, 14 asynchronous after the first synchronous verification, zero fallbacks, finite metrics. Peak allocated GPU bytes remain 57,192,554,496. Final independent timing is pending; do not promote the short screen to a full-training result.
- Alternating-block checkpointing on both trainable roles: rejected. It OOMed in the second critic forward while allocating 342 MiB for rotary operations. Device capacity was 79.18 GiB; process usage 79.04 GiB, allocated 75.40 GiB, reserved-unused 2.35 GiB. Exit 1 and logs retained; GPU returned idle. This run never received a numerical or timing PASS.
- Deferred norm reads: five-step deterministic parameter/gradient/Adam/EMA/RNG comparison matched the original baseline. Its short timing outcome is recorded below.

## Iteration 7: separate EMA copy stream

[Copy-stream EMA](../../src/ultrafast_wan/copy_stream_ema.py) extends async CPU EMA by placing the FP32-to-pinned-host snapshot on a dedicated CUDA stream, ordered after the current optimizer. Before the next optimizer, the training stream waits on the copy event; source tensors are recorded on the copy stream to preserve allocation lifetime. The host need not synchronize at this dependency. State/validation consumers and timing boundaries still wait for the completed CPU update. Raw class callers must use the snapshot guard on the mutation stream; the training callback enforces it for the pinned DMD2 lifecycle.

The queued component check adds a delayed copy-stream dependency and a guarded immediate parameter mutation, then compares against the upstream EMA. Only an exact full-state diagnostic and successful real copy-stream counters permit timing. This candidate has no results until its receipts are present.

Deferred-norm short windows were 7.67792 and 7.62493 s/outer (mean 7.65143), versus async EMA's 7.66006. The approximately 0.11% difference is below observed window variation, so it is not a resolved incremental benefit and is not automatically stacked into the final candidate.

FSDP residency also matched all six diagnostic categories; its default-FA3 windows were 7.66676 and 7.60512 s/outer (mean 7.63594). The approximately 0.31% difference versus async EMA remains below observed window variation and does not justify stacking the added lifecycle complexity. Critic tail retention of four blocks passed the same state comparison with peak allocated bytes 57,195,700,224; the larger predeclared candidates remain pending.

Critic tail retention of eight blocks matched all diagnostic categories with peak allocated bytes 71,527,814,656 (66.62 GiB), below the predeclared 70 GiB cap. Repository verification `PYTHONDONTWRITEBYTECODE=1 python3 tools/verify.py --plans` passed all 126 offline tests and command-construction plans; raw output: `runs/rba-loop-20261206/repository-checks.log`. This check does not execute GPUs or validate four-rank training.

Critic tail retention of twelve blocks failed with CUDA OOM (342 MiB requested; 300.31 MiB free; 76.29 GiB allocated, process 78.86 GiB on a 79.18 GiB device). No numerical/timing PASS is assigned. The sweep stopped as predeclared and selected eight blocks for screening. Raw failure: `runs/rba-loop-20261206/numeric-retain12.log`.

The eight-block timing run subsequently OOMed during student backward at iteration 10: 498 MiB requested, 264.25 MiB free, 74.07 GiB allocated. Its five-step diagnostic did not cover this later trajectory memory peak. It is rejected for use despite the earlier numerical match. A follow-up screen of the already numerically verified four-block candidate is queued after the copy-stream investigation; all failed artifacts are preserved.

The no-grad compiled residual candidate passed every five-step diagnostic category, with 780 compiled calls, 360 unchanged grad-path calls and zero fallbacks. Peak allocation was 57,192,554,496 bytes. First-live exact comparison passed. Default-FA3 timing remains a separate gate.

Compiled residual default-FA3 windows were 7.60840 and 7.56834 s/outer (mean 7.58837), approximately 0.94% below async EMA. Despite exact diagnostics and zero fallbacks, this is below the 2% adoption floor and is not stacked into the final candidate. The same floor excludes the smaller deferred-norm/residency differences; independent final B–C–B additionally checks drift/clock/workload gates.

Copy-stream component checks passed: 825 tensor shapes × 3 updates (2475 exact comparisons), unchanged model/RNG, CPU/BF16 fallback, state roundtrip, fresh-object restore, EMA apply/restore, and an explicitly delayed copy followed by guarded immediate mutation. Three fast updates, two asynchronous copy-stream enqueues, pinned bytes 5,675,987,200. This is a component check; the real DMD diagnostic and timing remain separate.

Copy-stream real five-step DMD diagnostics matched every recorded state category against the original baseline. Four copy-stream enqueues were observed after the synchronous first update, with no fallback and unchanged peak allocated bytes 57,192,554,496. Default-FA3 timing follows independently.

Copy-stream windows were 7.71142 and 7.69107 s/outer (mean 7.70125), about 0.54% slower than ordinary async EMA. It is not selected. Correctness alone does not establish useful overlap; extra stream/lifetime/event bookkeeping yielded no measured benefit here.

Four-block fallback completed 15 iterations: 7.62990 and 7.58540 s/outer (mean 7.60765), peak 68,250,941,952 bytes (63.57 GiB). Its approximately 0.68% increment is below adoption threshold while increasing memory; it is not selected. Candidate search therefore selects ordinary `AsyncEMACallback` alone. `selection.json` freezes this decision before final independent B–C–B, each arm 20 warmup + 3×35 measured outer iterations. No tested auxiliary optimization is stacked.

Final timing attempts v1/v2 were blocked before any GPU training because NVML v1 reported 503,185,408 reserved/used bytes while nvidia-smi reported zero application MiB, utilization was zero and compute process list was empty. The initial cleanup-race suspicion was not the cause. NVML memory v2 is unavailable in this runtime. The idle gate now checks nvidia-smi application memory <=256 MiB, retaining zero compute processes and <=5% utilization. Old/new source hashes and failed logs are preserved in `idle-preflight-correction.json`; no timing result or numerical threshold informed this fix. Telemetry memory remains explicitly NVML v1 including reservation.

Attempt v3 then failed before training because pinned FastVideo `device_id_to_physical_device_id` parses CUDA_VISIBLE_DEVICES entries as integers. The final runner now uses a numeric ordinal with PCI_BUS_ID ordering and audits its Torch UUID against the frozen NVML UUID before measurement. Upstream is unchanged; old runner, failure logs and telemetry remain retained. This is a launcher compatibility correction, with no candidate timing observed.

## Additional upstream research requested during final timing

The owner pointed to earlier ResearchBoost-Agent DMD optimizations. Reviewed its local result index and primary project documentation:

- [Faster-DMD](https://github.com/AI4AI-for-Anything/Faster-DMD): SD1.5 one-step UNet DMD2 + GAN; reported 1.72× short benchmark and 1.67× 2,000-iteration continuation. Compilation, selected no-grad BF16, reduced recomputation and host/DDP overhead are described in the [runtime review](https://github.com/AI4AI-for-Anything/Faster-DMD/blob/main/docs/change-views/review-table.md). Its architecture, hardware and baseline differ from this Wan task.
- [Faster-SelfForcing training switches](https://github.com/AI4AI-for-Anything/Faster-SelfForcing/blob/c9df0f55c66c083f2381443cea22ad80d86a7d4b/docs/training.md): Wan video DMD, reported 2.08× on two H200-class devices with a different teacher, causal rollout, historical FA3 build and statistical gate. Async EMA, no-sync rollout, selective attention retention, cross-attention K/V reuse and fused normalization/RoPE are relevant ideas; its measured speedup is not transferable to this workload.

Read-only reference files and hashes were archived at `research-references/`, fixed Faster-SelfForcing tree `c9df0f55c66c083f2381443cea22ad80d86a7d4b`; nothing from it was installed or executed. Its Apache-2.0 license was retained with the source. The existing independent timing remains frozen.

A concrete new lead supersedes an earlier assumption: the installed FA3 interface declares `flash_attn_3::_flash_attn_forward` as a torch custom op, whereas pinned FastVideo's selective retention list omits it and its comment says all FA3 paths are non-dispatcher. [Faster-SelfForcing sac.py](https://github.com/AI4AI-for-Anything/Faster-SelfForcing/blob/c9df0f55c66c083f2381443cea22ad80d86a7d4b/wan/modules/sac.py) explicitly saves this op. A bounded candidate can retain only attention outputs instead of whole blocks, potentially avoiding the memory cost that rejected earlier candidates. This is a static feasibility finding, not an executed saved/reused count or speedup yet.

Cross-attention also has an existing cache argument in `WanT2VCrossAttention`, but the active bidirectional block does not pass one. Reuse must be scoped to unchanged prompt/weights within no-grad rollout, cleared before parameter updates, and must not bypass gradient-bearing projections. Direct porting of causal KV-cache CUDA graphs is inappropriate. The published LayerNorm fusion also assumes BF16 normalization/modulation boundaries; our initial block norm runs in FP32, so its exactness claim cannot be copied without a new kernel-level check.


Async final B–C–B v4 completed all three arms, but did **not** pass the frozen timing gate: baseline medians 9.82547 and 11.04248 s/outer; candidate 7.45950. `valid_windows=false`, `resolved_timing_benefit=false`; clocks/workload/exclusivity checks passed. The earlier 1.317× interim observation is not a final accepted speedup. Preserve all raw results; do not relax thresholds. The next independently frozen candidate retains FA3 attention outputs for 30 critic blocks, with async EMA unchanged, and must pass full-state diagnostics before timing.

FA3 attention-only retention for all 30 critic blocks passed five deterministic diagnostic iterations: all parameters, clipped gradients, Adam state, EMA, CPU and CUDA RNG matched the original baseline exactly. Actual critic custom-op saves/reuses: 300/300. Peak allocated bytes: 57,191,505,920; EMA fast updates 5, asynchronous updates 4, zero fallbacks. The independent default-FA3 15-iteration screen is running; no incremental speedup is claimed yet. Raw evidence: `numeric-attention30/`, `numeric-attention30-comparison.json`, `processes-attention30.json`.

The critic-only attention retention screen completed all 15 iterations without OOM: windows 7.81367 and 7.48543 s/outer (mean 7.64955); peak 59,106,769,408 bytes (55.05 GiB), actual saved/reused 900/900, zero EMA fallback. Difference versus the earlier async screen is only 0.14%, below the 2% adoption floor and window variation. It is not selected. Both-role retention remains unexecuted, and the invalid final async timing still needs a stable independent rerun. Post-edit verification passed 126 offline tests and all dry-run plans (`repository-checks-attention.log`).

Follow-up v5 is predeclared after v4 invalidation: keep the exact 20+3×35 windows and all acceptance gates, but bind both references and candidate to the same eight physical CPU cores on the GPU NUMA node. This controls CPU migration; it neither reserves those CPUs exclusively nor proves NUMA placement caused v4 noise. No model/workload/baseline-source changes. All v4 evidence remains invalid and retained; any new result will be labeled with this changed shared execution environment.

Both-role FA3 retention: first attempt was interrupted during loading and produced no result. The fresh detached `numeric-attention-both-r2` completed five iterations and matched all six recorded state categories exactly. Student attention saved/reused 60/60, critic 300/300; peak allocated bytes 57,192,554,496; EMA fast 5, async 4, fallback 0. Default-FA3 screen is separate and pending. Queue PID/logs and subsequent v5 launch plan are recorded in the ignored WORK_LOG.

The both-role default-FA3 screen is **invalid due to external contention**, not a candidate capacity failure: another project started a GPU process during model loading and occupied approximately 51.5 GiB, causing a 160 MiB allocation OOM before training. No external process was stopped. The queued v5 B–C–B was correctly refused by its idle gate before timing; its automatic selection receipt is not evidence against the candidate. Hardware audit also found the active GPU UUID changed since v4/critic-only timing. Therefore historical timing screens cannot select a winner on this new device: first collect a fresh same-device async reference and both-role screen, then freeze the choice for B–C–B. Exact deterministic diagnostic equality remains recorded, but is not a same-device repeated-baseline calibration.
