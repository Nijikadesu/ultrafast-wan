# Training optimization continuation — 2026-12-10

Status: completed; independent timing accepted and both representative traces archived. **Async EMA + both-role FA3 attention retention reduces steady-state iteration time from 9.79161 to 7.21100 seconds (1.3579×, 26.36% less time).** This is single-H100 development validation, not an official RBA or four-rank/full-training result.

The user resumed the paused loop and requested stable optimizations and representative traces. Existing environment, native-conversion-v1 assets, data and pinned upstream baseline are reused. The new GPU is independently recorded; old-device timing is not reused for selection.

## Frozen execution plan

Raw evidence is under `runs/rba-loop-20261210/`. `plan.json`, `source-freeze.json`, copied original/candidate configurations and `hardware.json` bind commands, source hashes, seed, workload, GPU identity and CPU affinity. `processes.json` records executed commands, returns, timestamps and allocation costs. Runtime/version receipts accompany each run.

1. Two fresh five-iteration deterministic-FA3 baseline recordings, then async EMA and both-role attention retention diagnostics; require exact parameter/gradient/Adam/EMA/RNG equality.
2. Same-device default-FA3 screens, 5 warmup + 2×5 measured iterations. Keep async alone unless attention retention adds at least 2% preliminary benefit within 70 GiB allocated memory.
3. Fresh-process B–C–B: 20 warmup + 3×35 measured iterations each; original window stability, drift, GPU exclusivity, clock and workload gates remain unchanged.
4. Separate baseline/selected profiles: six iterations, recording student-update and critic-only phases at steps 5/6. Preserve compressed Chrome traces, exact roundtrip/SHA256 receipts, kernel tables and inclusive host stage ranges. Profiler durations are not substituted for speed measurements.

The bounded queue is limited to three wall-clock hours. It yields only its own process group if foreign GPU compute appears. It never stops another project's task. A 512 MiB temporary storage write probe is recorded and removed before execution; no model/checkpoint/cache cleanup is requested.

Execute entry (default without `--execute` only prints the plan):

```bash
source scripts/activate_project.sh
"$UF_PYTHON" runs/rba-loop-20261210/run_loop.py --execute
```

The actual detached launch, PID and log are retained in the local work log. No formal 4000-iteration training, environment rebuild, upstream mutation or publication is part of this continuation.

Repository validation passed 126 dependency-free tests and all command-construction plans before long timing (`repository-checks.log`). The evidence index requires all six exact diagnostic categories, a passing independent timing verdict and verified nonempty trace archives before labeling stable timing. The index never turns a missing result into PASS.

Fresh-device calibration completed: two independent deterministic five-step baseline recordings matched gradients, parameters, Adam state, EMA and CPU/CUDA RNG exactly. Pinned FastVideo HEAD plus the exact declared compatibility diff and clean pinned ResearchBoost-Agent revision were verified (`upstream-check.json`). Asset/data receipt hashes are bound separately in `provenance.json`; this is not a new full-weight checksum audit.

Async EMA on the current device passed all six exact diagnostic categories against the repeated baseline. Five fast EMA updates (four asynchronous after first-update verification), zero fallbacks; peak allocated 57,192,554,496 bytes; pinned host staging 5,675,987,200 bytes. This establishes the five-step diagnostic result, not a long-run quality or timing verdict.

Both-role selective attention retention also matched all six diagnostic categories. Actual student saves/reuses: 60/60; critic: 300/300. Both candidates therefore advance to independent default-FA3 screens on this device. A narrower FA3-helper cache idea is archived only as an unexecuted private prototype; it is excluded from this frozen queue and has no correctness or speed claim.

Async default-FA3 screen completed 15 iterations: 7.72708 and 7.65522 s/outer (mean 7.69115), 15 fast EMA updates, 14 asynchronous, zero fallbacks; peak allocated 57,192,554,496 bytes. This is a preliminary same-device reference for candidate selection, not an accepted baseline-relative speedup.

Both-role retention completed the default-FA3 screen: 7.47514 and 7.37637 s/outer (mean 7.42576), a preliminary 3.4506% reduction versus same-device async-only. Peak allocated 61,498,636,800 bytes (57.27 GiB), below 70 GiB. Student saves/reuses 180/180, critic 900/900; all 15 EMA updates used the fast path with zero fallback. `selection.json` freezes the combined async+attention candidate before independent B–C–B. This is a screen selection, not a stable isolated SAC effect.

Independent baseline-a completed 125 iterations: window seconds/outer 9.75139, 9.79422, 9.79175; median 9.79175, internal range 0.437%. This arm passes its window check; the completed B–C–B verdict is below.

Independent combined candidate completed 125 iterations: windows 7.20528, 7.22233, 7.21100 s/outer; median 7.21100, internal range 0.236%. All 125 EMA updates used the fast path (124 asynchronous), zero fallback, finite metrics, peak allocated 61,498,636,800 bytes. The subsequent baseline-b confirms the timing verdict below.

## Independent timing accepted
The combined async EMA + both-role FA3 attention retention candidate passed the predeclared single-GPU steady-state timing gates. Numerical diagnostics and full-training/quality acceptance remain distinct.
| Arm | Window 1 s/outer | Window 2 | Window 3 | Median | Range / median |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline-a | 9.75139 | 9.79422 | 9.79175 | 9.79175 | 0.437% |
| candidate | 7.20528 | 7.22233 | 7.21100 | 7.21100 | 0.236% |
| baseline-b | 9.76840 | 9.79765 | 9.79148 | 9.79148 | 0.299% |

Reference 9.79161 → candidate 7.21100 s/outer: **1.3579×**, **26.36% lower time**. All window, clock, exclusivity and workload-counter gates passed. Final timing process allocation cost: 1.1189 GPU-hours; this excludes earlier candidate checks and later profiles.

Candidate counters at iteration 125: student attention saves/reuses 1500/1500; critic 7500/7500; EMA updates 125 (124 asynchronous), zero fallback. Peak allocated memory was 57,192,554,496 bytes baseline versus 61,498,636,800 candidate; additional pinned host staging 5,675,987,200 bytes. The 3.45% SAC increment is preliminary screening evidence, not a separately established long-window causal effect.


## Representative traces and mechanism

Both profiles record step 5 (student update) and step 6 (critic-only), separately from timing. The following are inclusive main-thread host ranges; GPU annotation duplicates (`pid=0`) are excluded. These spans include waits and must not be added to kernel durations or used as benchmark speedup.

| Host range | Baseline step 5 / 6 (s) | Candidate step 5 / 6 (s) |
| --- | ---: | ---: |
| Forward/loss (`single_train_step`) | 7.471 / 3.022 | 7.465 / 3.025 |
| Backward | 3.794 / 1.878 | 3.367 / 1.670 |
| Iteration-end callback | 2.478 / 2.399 | 0.0218 / 0.0227 |

Across the two recorded iterations, FA3 forward kernels fall from 1200 to 1020 calls (summed kernel durations 4.217 → 3.546 s); FA3 main backward kernels remain 180 calls (1.806 → 1.775 s). This supports reduced attention recomputation. Async EMA moves CPU arithmetic off the main thread; that background worker may be absent from Torch profiler, so its work has not disappeared. Timing explicitly drains outstanding EMA at window boundaries.

Local, ignored evidence:

- `runs/rba-loop-20261210/trace-baseline/trace.json.gz`: original 344,487,852 bytes, archive 30,444,265 bytes; raw SHA256 `869bc5e412f72ca2ece06a9919648c9dcd20b3804b83e0d4c3cd046b9c8ce935`.
- `runs/rba-loop-20261210/trace-selected/trace.json.gz`: original 352,612,880 bytes, archive 31,119,582 bytes; raw SHA256 `427085c3e5c4854662f3367935d8455bfa4404348a3fa8fd29d1a09aa1597724`.
- Both `trace-receipt.json` files verify exact decompression roundtrips and nonempty kernel events; `kernels.json` and `stage-ranges.json` retain detailed tables. Decompress a copy to inspect in a Chrome-trace-compatible viewer.
- `trace-comparison.json` and `compare_traces.py` contain the reproducible extraction above. `evidence-index.json` reports `stable_timing_with_diagnostic_evidence`; `completion.json` confirms all queue stages completed.

The entire queue consumed 1.8993 process-allocation GPU-hours including startup, numerical checks, screens, independent timing and profiles. This is allocation duration, not GPU-active kernel time or historical optimization cost.

## Stable optimization and remaining boundaries

The selected independent configuration uses `ultrafast_wan.async_ema.AsyncEMACallback` and `ultrafast_wan.attention_checkpoint_wan.AttentionCheckpointWanModel` on student and critic, retaining FA3 outputs in all 30 blocks per role. Original production defaults and pinned upstream source remain unchanged. Exact executed commands, resolved configuration copies and runtime receipts are retained with the frozen queue; existing output directories are protected.

The workload remains per-rank batch 1, 77 frames at 448×832, FP32 master parameters/Adam with BF16 compute, student update every five iterations and critic/EMA every iteration. Existing 5,000-row embeddings and native-conversion-v1 weights are reused. No data reduction, precision change, loss or learning-rate change contributes to the reported benefit.

Five-step deterministic-FA3 diagnostics establish exact recorded state agreement; default-FA3 long windows establish timing. Neither establishes full-run quality, save/resume behavior, event-inclusive speedup or four-rank communication performance. Those gates remain pending before production adoption. The isolated attention-cache effect needs its own longer async-only control if claimed separately.

Two further ideas (narrower FA3-helper caching and unchanged-student EMA snapshot reuse) are retained as unexecuted private proposals, not accepted optimizations. The present loop establishes a stable combined result; it does not claim a global optimization limit. Next iterations must freeze a new candidate protocol and pass the same numerical, memory and independent timing gates.
