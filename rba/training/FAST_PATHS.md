# Wan training fast-path inventory

Evidence applies to the pinned FastVideo source and the original resolved formal configuration. A switch's availability is not evidence that it is faster or numerically acceptable.

| Path | Current evidence / enabling condition | Numerical validation / next gate |
| --- | --- | --- |
| FA3 attention | `FASTVIDEO_ATTENTION_BACKEND=FLASH_ATTN`, FA4 disabled; H100 trace contains FA3 forward and backward | Existing path is active; backend substitutions require new comparison |
| Text embeddings | Existing 5,000-row train Parquet data; T5 negative prompt encoded at startup | Already removes positive-prompt T5 from each iteration; preserve split and values |
| Full activation checkpointing | Original recipe uses `full`; same in development runs | Recompute policy changes require gradients/RNG/memory and full-training checks |
| Selective `ops` checkpointing | Pinned FastVideo excludes FA3, but inspection of the installed FA3 interface found `flash_attn_3::_flash_attn_forward` registered as a custom op; Faster-SelfForcing explicitly saves that op | The upstream comment is stale for this installed interface. Merely changing `full` to `ops` still misses it; critic-only was not selected. On 2026-12-10 both-role policy plus async EMA passed repeated five-step exact diagnostics and independent 125-iteration B–C–B: combined 1.3579× speedup. Its isolated 3.45% screen increment is preliminary, not independently established |
| Fused AdamW | Factory supports `training.optimizer.fused`; absent in original config | N1 candidate; do not enable without baseline calibration and trajectory gate |
| Torch compilation | Original recipe disables model and train-function compilation | N1 candidate; graph coverage/recompilation, full-layer gradients and phase switching need verification |
| CPU EMA transfer | Baseline synchronously copies every local FP32 shard, then performs CPU mul/add | Opt-in pinned and asynchronous staging candidates passed full-shape component checks; async also matched five-step deterministic full-state diagnostics. Combined async + both-role attention timing passed on 2026-12-10; four-rank, full-quality and save/resume acceptance remain pending |
| Unchanged-student EMA snapshot reuse | Guarded prototype preserves every CPU EMA update; full-shape and ten-step original-baseline state checks passed; 15 real iterations made 4 snapshots and 11 reuses | 2026-12-11 same-device screen improved only 0.0946%, below 2%; not adopted. See [follow-up evidence](../../docs/validation/training-rba-loop-2026-12-11.md) |
| Loader workers/prefetch | Original uses zero workers; real cached Parquet reader retained | Profile actual loader stalls before changing workers; preserve order/RNG and resume |
| Checkpoint and validation | Original every 200 iterations; historical event boundaries are a small fraction of total elapsed time | Keep frequency; asynchronous save requires complete final flush, resume and event-inclusive measurement |

Profiler ranges are CPU host spans including waits, not additive exclusive GPU durations. The native RBA kernel table is under ignored run evidence. No Nsight hardware counters or measured bandwidth peak are available, so no bandwidth-efficiency claim is made.

Current stable timing and representative trace evidence: [2026-12-10 loop report](../../docs/validation/training-rba-loop-2026-12-10.md). Production defaults remain unchanged.
