# Guarded EMA snapshot reuse — 2026-12-11

Status: completed; candidate not adopted after screening; both representative traces archived. No new accepted speedup. The previously accepted combined optimization remains unchanged; see [2026-12-10 evidence](training-rba-loop-2026-12-10.md).

## Hypothesis and unchanged work

The pinned DMD2 method updates student parameters every five outer iterations but performs CPU EMA every iteration. Reusing a verified unchanged student snapshot could avoid repeated D2H transfers while retaining every original FP32 CPU multiply/add. The previous optimized two-iteration trace contains 0.319 seconds of summed pinned D2H copy durations, suggesting limited remaining opportunity; this is not exclusive iteration time or a speed estimate.

The experimental `SnapshotReuseEMACallback` applies only to the pinned DMD2 method. Reuse requires a critic-only iteration, successful live verification, and matching canonical parameter names, tensor versions, storage pointers, shapes, strides, dtype and device. The first live reuse is checked against actual weights. State loading, shadow initialization and EMA weight swapping/export invalidate the snapshot. Unsupported paths retain the original transfer behavior. Fast-path usage is required, not inferred from configuration.

The original per-rank batch, precision, shapes, seed, data, losses, learning rates and optimizer/EMA schedules remain unchanged. Production defaults, original baseline and frozen measurement code are unchanged. This is single-H100 development, not formal training, four-rank validation or official RBA acceptance.

## Frozen validation plan

Evidence lives under ignored `runs/rba-loop-20261211/`; the newly allocated GPU is independently recorded. `plan.json`, `source-freeze.json`, resolved configurations, `hardware.json` and `processes.json` bind source hashes, commands, hardware, timestamps and cost.

1. Full 825-weight-shape EMA component checks and lifecycle invalidation checks.
2. Two original-baseline ten-step deterministic-FA3 recordings, then a ten-step candidate recording. Require exact gradient, parameter, Adam, EMA and CPU/CUDA RNG summaries. Ten steps cover two student updates.
3. Default-FA3 screens against the incumbent async EMA + both-role attention cache: 5 warmup + 2×5 measured iterations. Require at least 2% preliminary incremental reduction and at most 70 GiB allocated memory before longer measurement.
4. If selected, independent incumbent–candidate–incumbent, 20 warmup + 3×35 measured iterations per process. Existing stability, drift, clock, exclusivity and workload gates remain unchanged. Do not multiply this device's incremental ratio by an older device's baseline ratio.
5. Separate incumbent/candidate six-step profiles capture student-update step 5 and critic-only step 6. Trace compression preserves exact original bytes by verified SHA256 roundtrip.

The queue is bounded to three hours and stops only its own child process group if foreign GPU compute appears. Existing output paths are protected. No external process is stopped.

## Completed component evidence

`component.json` reports 825 shapes × 10 EMA updates = 8250 exact tensor comparisons. The candidate performed three snapshots and seven reuses while retaining all ten EMA updates. RNG, version/storage mutation, state load, EMA swap/export/init invalidation, fresh-object resume and CPU/BF16 fallback checks passed. These synthetic full-shape checks do not establish real-FSDP reuse or training speed.

Dependency-free repository verification and all entry dry-run plans passed (`repository-checks.log`). Raw GPU evidence stays ignored; no weights, full datasets, traces or private machine paths are added to version control.

## Ten-step real-training diagnostics

Two fresh original-baseline recordings matched all six categories exactly. The combined candidate with snapshot reuse then matched the same original baseline in gradients, parameters, EMA, Adam and CPU/CUDA RNG. This deterministic-FA3 diagnostic covers two student updates; it does not establish long-run quality. Actual FSDP counters: 10 EMA fast updates, 9 asynchronous, zero fallbacks, three snapshots, seven verified reuses. Peak allocated memory was 61,498,636,800 bytes; pinned staging was 5,675,987,200 bytes. Student attention save/reuse counts were 120/120, critic 600/600. `numeric-candidate-comparison.json` and the numerical/metric receipts contain the results.

## Default-FA3 screen: no adoption

| Arm | Window 1 s/outer | Window 2 | Mean |
| --- | ---: | ---: | ---: |
| Incumbent async EMA + both-role attention cache | 7.37756 | 7.40984 | 7.39370 |
| Added guarded snapshot reuse | 7.40062 | 7.37279 | 7.38671 |

Observed reduction is only **0.0946%**, below the frozen 2% selection threshold. The window differences change sign. This does not establish a speed benefit; `selection.json` records `selected_new_candidate: false`. Per the predeclared plan, no longer B–C–B is launched for this candidate. Retain the previous accepted combination and its independently measured 1.3579× result; do not attach a new speedup to this candidate.

## Representative traces and interpretation

Both profiles completed with the same student-update step 5 and critic-only step 6 schedule. Raw traces are recoverable byte-for-byte from verified gzip archives. `trace-comparison.json` and `analyze_traces.py` record the extraction.

| Observation | Incumbent | Snapshot-reuse candidate |
| --- | ---: | ---: |
| Pinned D2H events in captured trace | 2427 | 841 |
| Summed pinned D2H GPU duration | 0.3410 s | 0.1166 s |
| Main-thread iteration-end callback, step 5 | 21.13 ms | 35.64 ms |
| Main-thread iteration-end callback, step 6 | 22.38 ms | 16.46 ms |
| Captured compute kernel calls | 88495 | 88495 |

Transfers are reduced, but the version/storage metadata scan and cache management remain on the main thread, including student-update iterations where a new snapshot is required. The profiled callback becomes longer on step 5 and shorter on step 6. This is consistent with overhead and overlap limiting the net benefit; the screen establishes only that the combined effect is below the selection gate, not an exact causal decomposition.

Host ranges include waits and must not be added to summed GPU durations. Asynchronous transfers can cross profiler boundaries, so total trace event counts are not an exact per-iteration copy count; use the explicit snapshot counters for that. The background EMA CPU worker may be absent from Torch profiler. No claim is made that CPU EMA arithmetic vanished or that the transfer-duration reduction equals an iteration-time reduction.

Trace archives (local and ignored):

- `runs/rba-loop-20261211/trace-incumbent/trace.json.gz`: 31,124,892 compressed bytes; raw SHA256 `d8314bd6ca7a08cae3f3f3e630d9b0467c375687f15910f977079e295dc50ff2`. `trace-receipt.json` verifies exact roundtrip; `stage-ranges.json` and `kernels.json` retain detailed summaries.

- `runs/rba-loop-20261211/trace-candidate/trace.json.gz`: 31,046,267 compressed bytes; raw SHA256 `60d33b39645dc24ebc02083bfb33c9efb1f84746c956f54ecee369c057f5882b`. `trace-receipt.json` verifies exact roundtrip; `stage-ranges.json` and `kernels.json` retain detailed summaries.

`evidence-index.json` reports `completed_not_adopted`: exact ten-step diagnostics and both trace archives passed; no incremental speedup accepted. The full queue cost was **0.80845 process-allocation GPU-hours**, including startup, component checks, repeated diagnostics, screens and profiles. It excludes earlier optimization rounds and is not GPU-active kernel time.

## Disposition and next boundaries

Keep `snapshot_reuse_ema.py` as an opt-in experimental candidate with its rejection evidence; do not enable it in production or add its screen ratio to the accepted result. The previous async EMA + both-role FA3 attention combination remains the selected development implementation. No formal training, four-GPU run, upstream modification, weight download, environment rebuild or publication was performed.

A narrower FA3-only cache dispatch remains an unexecuted proposal from the prior round. It needs separate component and full-state checks before measurement. Full-training quality, event-inclusive saving/validation, actual checkpoint restore and four-rank performance remain separate acceptance gates. This round does not claim a global optimization limit.
